"""Fast, high-ROI Round 2 ensemble to push 5-fold OOF ROC-AUC toward >= 0.96900.

Reuses Round 1 OOF/test arrays (oof_xgb, oof_lgb, oof_cat) and adds 3 fast,
diverse GPU-accelerated models on enriched Homesite features:
  1. CAT-d8-float (GPU, depth=8, l2_leaf_reg=10, rich row stats)
  2. XGB-deep-col25 (GPU, max_depth=8, colsample_bytree=0.25, lr=0.015)
  3. LGB-wide-d10 (CPU 16 cores, num_leaves=127, colsample_bytree=0.25, lr=0.015)

Then optimizes probability & logit blend across all 6 models.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent
OUT_DIR = DATA_DIR / "artifacts_ensemble"
TARGET = "QuoteConversion_Flag"
ID_COL = "QuoteNumber"
DATE_COL = "Original_Quote_Date"
N_SPLITS = 5
RANDOM_STATE = 42
CONST_COLS = ["PropertyField6", "GeographicField10A"]


def build_rich_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]:
    y = train_df[TARGET].astype(int).reset_index(drop=True)
    n_train = len(train_df)

    full = pd.concat(
        [train_df.drop(columns=[TARGET, ID_COL]), test_df.drop(columns=[ID_COL])],
        axis=0,
        ignore_index=True,
    )
    full = full.drop(columns=[c for c in CONST_COLS if c in full.columns])

    # Rich date features
    dt = pd.to_datetime(full[DATE_COL])
    min_dt = dt.min()
    full["Quote_Year"] = dt.dt.year.astype(np.int16)
    full["Quote_Month"] = dt.dt.month.astype(np.int8)
    full["Quote_Day"] = dt.dt.day.astype(np.int8)
    full["Quote_Weekday"] = dt.dt.weekday.astype(np.int8)
    full["Quote_DayOfYear"] = dt.dt.dayofyear.astype(np.int16)
    full["Quote_WeekOfYear"] = dt.dt.isocalendar().week.astype(np.int16)
    full["Quote_DaysSinceStart"] = (dt - min_dt).dt.days.astype(np.int16)
    full["Quote_IsWeekend"] = (dt.dt.weekday >= 5).astype(np.int8)
    full["Quote_DOY_Sin"] = np.sin(2 * np.pi * full["Quote_DayOfYear"] / 365.25).astype(np.float32)
    full["Quote_DOY_Cos"] = np.cos(2 * np.pi * full["Quote_DayOfYear"] / 365.25).astype(np.float32)
    full = full.drop(columns=[DATE_COL])

    # Parse Field10 string with commas
    if "Field10" in full.columns:
        full["Field10"] = full["Field10"].astype(str).str.replace(",", "", regex=False).astype(np.float32)

    obj_cols = full.select_dtypes(include="object").columns.tolist()
    for c in obj_cols:
        s = full[c].astype(str).str.strip()
        full[c] = s.where(full[c].notna() & (s != ""), other="__MISSING__")

    num_cols = [c for c in full.columns if c not in obj_cols and not c.startswith("Quote_")]
    num_arr = full[num_cols].to_numpy(dtype=np.float32)
    new_cols: dict[str, np.ndarray] = {}

    # Row-wise sentinel & rank-boundary counts (proven Homesite boosters!)
    new_cols["row_nan_count"] = np.isnan(num_arr).sum(axis=1).astype(np.float32)
    new_cols["row_neg1_count"] = (num_arr == -1).sum(axis=1).astype(np.float32)
    new_cols["row_zero_count"] = (num_arr == 0).sum(axis=1).astype(np.float32)
    new_cols["row_cnt_25"] = (num_arr == 25).sum(axis=1).astype(np.float32)
    new_cols["row_cnt_1"] = (num_arr == 1).sum(axis=1).astype(np.float32)

    # Group-wise -1, 0, mean, std (ignoring -1 & NaN)
    for pfx in ["GeographicField", "PersonalField", "PropertyField", "SalesField", "CoverageField"]:
        gcols = [c for c in num_cols if c.startswith(pfx)]
        if gcols:
            garr = full[gcols].to_numpy(dtype=np.float32)
            new_cols[f"neg1_cnt_{pfx}"] = (garr == -1).sum(axis=1).astype(np.float32)
            new_cols[f"zero_cnt_{pfx}"] = (garr == 0).sum(axis=1).astype(np.float32)
            new_cols[f"cnt25_{pfx}"] = (garr == 25).sum(axis=1).astype(np.float32)
            gclean = np.where(garr == -1, np.nan, garr)
            new_cols[f"gmean_{pfx}"] = np.nanmean(gclean, axis=1).astype(np.float32)
            new_cols[f"gstd_{pfx}"] = np.nanstd(gclean, axis=1).astype(np.float32)

    # Exact A - B pair differences + ratios
    col_set = set(full.columns)
    for c in sorted(num_cols):
        if c.endswith("A"):
            partner = c[:-1] + "B"
            if partner in col_set:
                a = full[c].to_numpy(dtype=np.float32)
                b = full[partner].to_numpy(dtype=np.float32)
                diff = np.where((a == -1) | (b == -1), np.nan, a - b).astype(np.float32)
                if np.nanstd(diff) > 0:
                    new_cols[f"diff_{c[:-1]}"] = diff

    # Extra high-signal near-duplicate differences
    extra_pairs = [
        ("PersonalField1", "PersonalField2"),
        ("PersonalField27", "PersonalField28"),
        ("GeographicField8A", "GeographicField6A"),
        ("GeographicField8A", "GeographicField11A"),
        ("SalesField1A", "SalesField1B"),
        ("PersonalField10A", "PersonalField10B"),
        ("SalesField4", "SalesField5"),
        ("PersonalField9", "PersonalField12"),
    ]
    for c1, c2 in extra_pairs:
        if c1 in col_set and c2 in col_set:
            a = full[c1].to_numpy(dtype=np.float32)
            b = full[c2].to_numpy(dtype=np.float32)
            new_cols[f"diff_{c1}_{c2}"] = np.where((a == -1) | (b == -1), np.nan, a - b).astype(np.float32)

    # Strong categorical interaction keys (for freq + OOF target encoding)
    inter_defs = [
        ("Field6", "CoverageField8"),
        ("Field6", "GeographicField64"),
        ("SalesField7", "PropertyField37"),
        ("PersonalField16", "PersonalField17"),
        ("PropertyField37", "PropertyField34"),
        ("Field6", "SalesField7"),
        ("CoverageField8", "CoverageField9"),
        ("GeographicField64", "PropertyField37"),
        ("PersonalField18", "PersonalField19"),
        ("PropertyField37", "SalesField5"),
        ("PropertyField29", "PropertyField37"),
    ]
    te_cols = list(obj_cols)
    for c1, c2 in inter_defs:
        if c1 in full.columns and c2 in full.columns:
            name = f"int_{c1}_{c2}"
            full[name] = full[c1].astype(str) + "_" + full[c2].astype(str)
            te_cols.append(name)

    for c in te_cols:
        vc = full[c].value_counts(dropna=False)
        new_cols[f"freq_{c}"] = full[c].map(vc).astype(np.float32).to_numpy()

    cat_str_df = full[te_cols].copy()
    for c in obj_cols:
        codes, _ = pd.factorize(full[c], sort=True)
        full[c] = codes.astype(np.float32)
    inter_names = [c for c in te_cols if c not in obj_cols]
    full = full.drop(columns=inter_names)

    eng_df = pd.DataFrame(new_cols, index=full.index)
    full = pd.concat([full, eng_df], axis=1)
    for c in full.columns:
        if full[c].dtype == np.float64:
            full[c] = full[c].astype(np.float32)

    X_tr = full.iloc[:n_train].reset_index(drop=True)
    X_te = full.iloc[n_train:].reset_index(drop=True)
    X_tr.attrs["cat_str"] = cat_str_df.iloc[:n_train].reset_index(drop=True)
    X_te.attrs["cat_str"] = cat_str_df.iloc[n_train:].reset_index(drop=True)
    return X_tr, X_te, y, te_cols


def compute_oof_te(
    cat_tr: pd.DataFrame,
    y_tr: pd.Series,
    cat_va: pd.DataFrame,
    cat_te: pd.DataFrame,
    te_cols: list[str],
    smoothing: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prior = float(y_tr.mean())
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    inner_splits = list(inner_skf.split(cat_tr, y_tr))
    tr_te = pd.DataFrame(index=cat_tr.index)
    va_te = pd.DataFrame(index=cat_va.index)
    te_te = pd.DataFrame(index=cat_te.index)
    for c in te_cols:
        col_name = f"te_{c}"
        oof_vals = np.full(len(cat_tr), prior, dtype=np.float32)
        for itr, iva in inner_splits:
            stats = y_tr.iloc[itr].groupby(cat_tr[c].iloc[itr]).agg(["count", "mean"])
            smooth = (stats["count"] * stats["mean"] + smoothing * prior) / (stats["count"] + smoothing)
            oof_vals[iva] = cat_tr[c].iloc[iva].map(smooth).fillna(prior).to_numpy(dtype=np.float32)
        tr_te[col_name] = oof_vals
        full_stats = y_tr.groupby(cat_tr[c]).agg(["count", "mean"])
        full_smooth = (full_stats["count"] * full_stats["mean"] + smoothing * prior) / (full_stats["count"] + smoothing)
        va_te[col_name] = cat_va[c].map(full_smooth).fillna(prior).to_numpy(dtype=np.float32)
        te_te[col_name] = cat_te[c].map(full_smooth).fillna(prior).to_numpy(dtype=np.float32)
    return tr_te, va_te, te_te


def main() -> None:
    t0 = time.time()
    print("Loading data ...", flush=True)
    train_raw = pd.read_csv(DATA_DIR / "train.csv.zip")
    test_raw = pd.read_csv(DATA_DIR / "test.csv.zip")
    test_ids = test_raw[ID_COL].values

    print("Building rich feature matrix ...", flush=True)
    X_base, X_test_base, y, te_cols = build_rich_features(train_raw, test_raw)
    cat_str_tr = X_base.attrs["cat_str"]
    cat_str_te = X_test_base.attrs["cat_str"]
    print(f"Rich matrix: train={X_base.shape}, test={X_test_base.shape}, TE cols={len(te_cols)}", flush=True)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(X_base, y))

    oof_c8 = np.zeros(len(X_base), dtype=np.float64)
    test_c8 = np.zeros(len(X_test_base), dtype=np.float64)
    oof_xd = np.zeros(len(X_base), dtype=np.float64)
    test_xd = np.zeros(len(X_test_base), dtype=np.float64)
    oof_lw = np.zeros(len(X_base), dtype=np.float64)
    test_lw = np.zeros(len(X_test_base), dtype=np.float64)

    f_c8, f_xd, f_lw = [], [], []
    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        tf = time.time()
        print(f"\n================ FOLD {fold}/{N_SPLITS} ================", flush=True)
        te_tr, te_va, te_te = compute_oof_te(
            cat_str_tr.iloc[tr_idx].reset_index(drop=True),
            y.iloc[tr_idx].reset_index(drop=True),
            cat_str_tr.iloc[va_idx].reset_index(drop=True),
            cat_str_te,
            te_cols,
            smoothing=20.0,
        )
        X_tr = pd.concat([X_base.iloc[tr_idx].reset_index(drop=True), te_tr], axis=1)
        X_va = pd.concat([X_base.iloc[va_idx].reset_index(drop=True), te_va], axis=1)
        X_te = pd.concat([X_test_base.reset_index(drop=True), te_te], axis=1)
        y_tr = y.iloc[tr_idx].reset_index(drop=True)
        y_va = y.iloc[va_idx].reset_index(drop=True)

        # 1. CatBoost float depth=8 (GPU, oblivious)
        m_c8 = CatBoostClassifier(
            iterations=6500,
            learning_rate=0.025,
            depth=8,
            l2_leaf_reg=10.0,
            random_strength=1.5,
            eval_metric="AUC",
            task_type="GPU",
            random_seed=RANDOM_STATE + 300 + fold,
            early_stopping_rounds=200,
            verbose=False,
        )
        m_c8.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True, verbose=False)
        pc8 = m_c8.predict_proba(X_va)[:, 1]
        oof_c8[va_idx] = pc8
        test_c8 += m_c8.predict_proba(X_te)[:, 1] / N_SPLITS
        ac8 = float(roc_auc_score(y_va, pc8))
        f_c8.append(ac8)
        print(f"  [CAT-d8]   AUC={ac8:.5f} (best_iter={m_c8.get_best_iteration()})", flush=True)

        # 2. XGBoost deeper low-colsample (GPU hist)
        m_xd = xgb.XGBClassifier(
            n_estimators=5500,
            learning_rate=0.015,
            max_depth=8,
            min_child_weight=10,
            subsample=0.78,
            colsample_bytree=0.25,
            reg_alpha=1.0,
            reg_lambda=5.0,
            gamma=0.1,
            tree_method="hist",
            device="cuda",
            eval_metric="auc",
            early_stopping_rounds=150,
            random_state=RANDOM_STATE + 400 + fold,
        )
        m_xd.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        pxd = m_xd.predict_proba(X_va)[:, 1]
        oof_xd[va_idx] = pxd
        test_xd += m_xd.predict_proba(X_te)[:, 1] / N_SPLITS
        axd = float(roc_auc_score(y_va, pxd))
        f_xd.append(axd)
        print(f"  [XGB-d8]   AUC={axd:.5f} (best_iter={m_xd.best_iteration})", flush=True)

        # 3. LightGBM wide low-colsample (16 CPU cores)
        m_lw = lgb.LGBMClassifier(
            n_estimators=5500,
            learning_rate=0.015,
            num_leaves=127,
            max_depth=10,
            min_child_samples=60,
            subsample=0.78,
            subsample_freq=1,
            colsample_bytree=0.25,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=RANDOM_STATE + 500 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        m_lw.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        plw = m_lw.predict_proba(X_va)[:, 1]
        oof_lw[va_idx] = plw
        test_lw += m_lw.predict_proba(X_te)[:, 1] / N_SPLITS
        alw = float(roc_auc_score(y_va, plw))
        f_lw.append(alw)
        print(f"  [LGB-w127] AUC={alw:.5f} (best_iter={m_lw.best_iteration_}) | fold={time.time()-tf:.1f}s", flush=True)

    np.save(OUT_DIR / "oof_cat_d8_rich.npy", oof_c8)
    np.save(OUT_DIR / "test_cat_d8_rich.npy", test_c8)
    np.save(OUT_DIR / "oof_xgb_d8_rich.npy", oof_xd)
    np.save(OUT_DIR / "test_xgb_d8_rich.npy", test_xd)
    np.save(OUT_DIR / "oof_lgb_w127_rich.npy", oof_lw)
    np.save(OUT_DIR / "test_lgb_w127_rich.npy", test_lw)

    # Load Round 1 saved arrays
    names = ["xgb_d6", "lgb_l63", "cat_d6", "cat_d8_rich", "xgb_d8_rich", "lgb_w127_rich"]
    oofs = [
        np.load(OUT_DIR / "oof_xgb.npy"),
        np.load(OUT_DIR / "oof_lgb.npy"),
        np.load(OUT_DIR / "oof_cat.npy"),
        oof_c8,
        oof_xd,
        oof_lw,
    ]
    tests = [
        np.load(OUT_DIR / "test_xgb.npy"),
        np.load(OUT_DIR / "test_lgb.npy"),
        np.load(OUT_DIR / "test_cat.npy"),
        test_c8,
        test_xd,
        test_lw,
    ]

    print("\n================ ALL 6 MODELS OOF AUC ================", flush=True)
    for n, o in zip(names, oofs):
        print(f"  {n:15s}: {roc_auc_score(y, o):.5f}", flush=True)

    O = np.vstack(oofs)
    T = np.vstack(tests)

    def neg_auc_prob(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, 1.0)
        if w.sum() == 0:
            return 0.0
        w = w / w.sum()
        return -float(roc_auc_score(y, w @ O))

    res_p = minimize(neg_auc_prob, x0=np.array([0.08, 0.08, 0.28, 0.32, 0.12, 0.12]), method="Nelder-Mead")
    wp = np.clip(res_p.x, 0.0, 1.0)
    wp = wp / wp.sum()
    auc_wp = float(roc_auc_score(y, wp @ O))
    test_wp = wp @ T

    eps = 1e-6
    OL = logit(np.clip(O, eps, 1 - eps))
    TL = logit(np.clip(T, eps, 1 - eps))

    def neg_auc_logit(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, 1.0)
        if w.sum() == 0:
            return 0.0
        w = w / w.sum()
        return -float(roc_auc_score(y, expit(w @ OL)))

    res_l = minimize(neg_auc_logit, x0=np.array([0.08, 0.08, 0.28, 0.32, 0.12, 0.12]), method="Nelder-Mead")
    wl = np.clip(res_l.x, 0.0, 1.0)
    wl = wl / wl.sum()
    auc_wl = float(roc_auc_score(y, expit(wl @ OL)))
    test_wl = expit(wl @ TL)

    print(f"\n  6-model Opt Prob Blend  AUC: {auc_wp:.5f} | {dict(zip(names, np.round(wp, 3).tolist()))}", flush=True)
    print(f"  6-model Opt Logit Blend AUC: {auc_wl:.5f} | {dict(zip(names, np.round(wl, 3).tolist()))}", flush=True)

    if auc_wl >= auc_wp:
        best_name, best_auc, best_test, best_w = "logit_6model", auc_wl, test_wl, wl
    else:
        best_name, best_auc, best_test, best_w = "prob_6model", auc_wp, test_wp, wp

    sub_path = OUT_DIR / "submission_ensemble_6model.csv"
    pd.DataFrame({ID_COL: test_ids, TARGET: best_test}).to_csv(sub_path, index=False)

    summary = {
        "single_models_oof_auc": {n: round(float(roc_auc_score(y, o)), 5) for n, o in zip(names, oofs)},
        "fold_aucs_round2": {
            "cat_d8_rich": [round(v, 5) for v in f_c8],
            "xgb_d8_rich": [round(v, 5) for v in f_xd],
            "lgb_w127_rich": [round(v, 5) for v in f_lw],
        },
        "blend_prob_oof_auc": round(auc_wp, 5),
        "blend_logit_oof_auc": round(auc_wl, 5),
        "best_blend": best_name,
        "best_weights": {n: round(float(w), 4) for n, w in zip(names, best_w)},
        "best_oof_auc": round(best_auc, 5),
        "elapsed_seconds": round(time.time() - t0, 1),
        "submission_path": str(sub_path),
    }
    (OUT_DIR / "ensemble_6model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n==> BEST 6-MODEL BLEND: {best_name} | 5-fold OOF ROC-AUC = {best_auc:.5f}", flush=True)
    print(f"Saved: {sub_path} ({summary['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
