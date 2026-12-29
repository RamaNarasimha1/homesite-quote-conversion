"""Full-feature 3-model ensemble targeting >= 0.96900 ROC-AUC on Homesite.

Models (exact same 5-fold StratifiedKFold):
  1. XGBoost (GPU hist)
  2. LightGBM (16 CPU cores, leaf-wise)
  3. CatBoost (GPU, oblivious trees)

Key feature engineering:
  - All cleaned features (~296 base features, constants dropped)
  - Field10 parsed from comma-formatted string to float
  - Rich calendar features from Original_Quote_Date
  - Row-wise and group-wise -1 / NaN / 0 counts
  - All A - B pair differences (ignoring -1 sentinels)
  - Extra near-duplicate differences (PersonalField1-2, 27-28, GeographicField8A-6A/11A)
  - Frequency encoding for categoricals + key interactions
  - Strictly out-of-fold smoothed Target Encoding inside every CV fold

Outputs saved to artifacts_ensemble/.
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
from scipy.stats import rankdata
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


def build_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]:
    y = train_df[TARGET].astype(int).reset_index(drop=True)
    n_train = len(train_df)

    full = pd.concat(
        [train_df.drop(columns=[TARGET, ID_COL]), test_df.drop(columns=[ID_COL])],
        axis=0,
        ignore_index=True,
    )

    # Drop known constant columns
    full = full.drop(columns=[c for c in CONST_COLS if c in full.columns])

    # Date features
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

    # Clean whitespace in object columns
    obj_cols = full.select_dtypes(include="object").columns.tolist()
    for c in obj_cols:
        s = full[c].astype(str).str.strip()
        full[c] = s.where(full[c].notna() & (s != ""), other="__MISSING__")

    # Original numeric columns before adding engineered numeric features
    num_cols = [c for c in full.columns if c not in obj_cols and not c.startswith("Quote_")]

    # Row-wise summary counts (strong Homesite signals!)
    num_arr = full[num_cols].to_numpy(dtype=np.float32)
    new_cols: dict[str, np.ndarray] = {}
    new_cols["row_nan_count"] = np.isnan(num_arr).sum(axis=1).astype(np.float32)
    new_cols["row_neg1_count"] = (num_arr == -1).sum(axis=1).astype(np.float32)
    new_cols["row_zero_count"] = (num_arr == 0).sum(axis=1).astype(np.float32)

    # Per-group -1 counts
    for pfx in ["GeographicField", "PersonalField", "PropertyField", "SalesField", "CoverageField"]:
        gcols = [c for c in num_cols if c.startswith(pfx)]
        if gcols:
            garr = full[gcols].to_numpy(dtype=np.float32)
            new_cols[f"neg1_cnt_{pfx}"] = (garr == -1).sum(axis=1).astype(np.float32)
            new_cols[f"zero_cnt_{pfx}"] = (garr == 0).sum(axis=1).astype(np.float32)

    # Exact A - B pair differences (ignoring -1 sentinels)
    col_set = set(full.columns)
    for c in sorted(num_cols):
        if c.endswith("A"):
            partner = c[:-1] + "B"
            if partner in col_set:
                a = full[c].to_numpy(dtype=np.float32)
                b = full[partner].to_numpy(dtype=np.float32)
                diff = np.where((a == -1) | (b == -1), np.nan, a - b).astype(np.float32)
                # Keep only non-constant diffs
                if np.nanstd(diff) > 0:
                    new_cols[f"diff_{c[:-1]}"] = diff

    # Extra high-signal near-duplicate differences found in Step 1
    extra_pairs = [
        ("PersonalField1", "PersonalField2"),
        ("PersonalField27", "PersonalField28"),
        ("GeographicField8A", "GeographicField6A"),
        ("GeographicField8A", "GeographicField11A"),
    ]
    for c1, c2 in extra_pairs:
        if c1 in col_set and c2 in col_set:
            a = full[c1].to_numpy(dtype=np.float32)
            b = full[c2].to_numpy(dtype=np.float32)
            new_cols[f"diff_{c1}_{c2}"] = np.where((a == -1) | (b == -1), np.nan, a - b).astype(np.float32)

    # Key categorical interactions (stored as string for freq + OOF target encoding)
    inter_defs = [
        ("Field6", "CoverageField8"),
        ("Field6", "GeographicField64"),
        ("SalesField7", "PropertyField37"),
        ("PersonalField16", "PersonalField17"),
        ("PropertyField37", "PropertyField34"),
    ]
    te_cols = list(obj_cols)
    for c1, c2 in inter_defs:
        if c1 in full.columns and c2 in full.columns:
            name = f"int_{c1}_{c2}"
            full[name] = full[c1].astype(str) + "_" + full[c2].astype(str)
            te_cols.append(name)

    # Frequency encoding for all categorical + interaction columns
    for c in te_cols:
        vc = full[c].value_counts(dropna=False)
        new_cols[f"freq_{c}"] = full[c].map(vc).astype(np.float32).to_numpy()

    # Ordinal encode categoricals (keep string keys separately for OOF TE)
    cat_str_df = full[te_cols].copy()
    for c in obj_cols:
        codes, _ = pd.factorize(full[c], sort=True)
        full[c] = codes.astype(np.float32)
    # Drop raw interaction strings (their freq + OOF TE numeric cols are used)
    inter_names = [c for c in te_cols if c not in obj_cols]
    full = full.drop(columns=inter_names)

    # Add engineered columns in one concat (avoids fragmentation)
    eng_df = pd.DataFrame(new_cols, index=full.index)
    full = pd.concat([full, eng_df], axis=1)

    # Downcast floats to float32 for speed/memory
    for c in full.columns:
        if full[c].dtype == np.float64:
            full[c] = full[c].astype(np.float32)

    X_tr = full.iloc[:n_train].reset_index(drop=True)
    X_te = full.iloc[n_train:].reset_index(drop=True)
    cat_tr = cat_str_df.iloc[:n_train].reset_index(drop=True)
    cat_te = cat_str_df.iloc[n_train:].reset_index(drop=True)

    # Pre-store placeholder columns for OOF target encoding? We'll compute cleanly inside each fold
    X_tr.attrs["cat_str"] = cat_tr
    X_te.attrs["cat_str"] = cat_te
    return X_tr, X_te, y, te_cols


def compute_oof_target_encoding(
    cat_tr: pd.DataFrame,
    y_tr: pd.Series,
    cat_va: pd.DataFrame,
    cat_te: pd.DataFrame,
    te_cols: list[str],
    smoothing: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute leak-free smoothed target encoding using inner 5-fold on train fold."""
    prior = float(y_tr.mean())
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr_te = pd.DataFrame(index=cat_tr.index)
    va_te = pd.DataFrame(index=cat_va.index)
    te_te = pd.DataFrame(index=cat_te.index)

    inner_splits = list(inner_skf.split(cat_tr, y_tr))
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
    OUT_DIR.mkdir(exist_ok=True)
    print("Loading train.csv.zip and test.csv.zip ...", flush=True)
    train_raw = pd.read_csv(DATA_DIR / "train.csv.zip")
    test_raw = pd.read_csv(DATA_DIR / "test.csv.zip")
    test_ids = test_raw[ID_COL].values

    print("Engineering features ...", flush=True)
    X_base, X_test_base, y, te_cols = build_features(train_raw, test_raw)
    cat_str_tr = X_base.attrs["cat_str"]
    cat_str_te = X_test_base.attrs["cat_str"]
    print(f"Base engineered matrix: train={X_base.shape}, test={X_test_base.shape}, TE cols={len(te_cols)}", flush=True)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(X_base, y))

    oof_xgb = np.zeros(len(X_base), dtype=np.float64)
    test_xgb = np.zeros(len(X_test_base), dtype=np.float64)
    oof_lgb = np.zeros(len(X_base), dtype=np.float64)
    test_lgb = np.zeros(len(X_test_base), dtype=np.float64)
    oof_cat = np.zeros(len(X_base), dtype=np.float64)
    test_cat = np.zeros(len(X_test_base), dtype=np.float64)

    xgb_folds, lgb_folds, cat_folds = [], [], []

    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        tf = time.time()
        print(f"\n================ FOLD {fold}/{N_SPLITS} ================", flush=True)

        # Leak-free out-of-fold target encoding for this fold
        te_tr, te_va, te_te = compute_oof_target_encoding(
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

        # 1. XGBoost (GPU)
        m_xgb = xgb.XGBClassifier(
            n_estimators=4500,
            learning_rate=0.02,
            max_depth=6,
            min_child_weight=5,
            subsample=0.80,
            colsample_bytree=0.45,
            reg_alpha=0.5,
            reg_lambda=2.0,
            gamma=0.1,
            tree_method="hist",
            device="cuda",
            eval_metric="auc",
            early_stopping_rounds=120,
            random_state=RANDOM_STATE + fold,
        )
        m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        px = m_xgb.predict_proba(X_va)[:, 1]
        oof_xgb[va_idx] = px
        test_xgb += m_xgb.predict_proba(X_te)[:, 1] / N_SPLITS
        ax = float(roc_auc_score(y_va, px))
        xgb_folds.append(ax)
        print(f"  [XGB] AUC={ax:.5f} (best_iter={m_xgb.best_iteration})", flush=True)

        # 2. LightGBM (CPU 16 threads)
        m_lgb = lgb.LGBMClassifier(
            n_estimators=4500,
            learning_rate=0.02,
            num_leaves=63,
            max_depth=-1,
            min_child_samples=50,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.45,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=RANDOM_STATE + fold,
            n_jobs=-1,
            verbose=-1,
        )
        m_lgb.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(120, verbose=False)],
        )
        pl = m_lgb.predict_proba(X_va)[:, 1]
        oof_lgb[va_idx] = pl
        test_lgb += m_lgb.predict_proba(X_te)[:, 1] / N_SPLITS
        al = float(roc_auc_score(y_va, pl))
        lgb_folds.append(al)
        print(f"  [LGB] AUC={al:.5f} (best_iter={m_lgb.best_iteration_})", flush=True)

        # 3. CatBoost (GPU)
        m_cat = CatBoostClassifier(
            iterations=6000,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=5.0,
            eval_metric="AUC",
            task_type="GPU",
            random_seed=RANDOM_STATE + fold,
            early_stopping_rounds=200,
            verbose=False,
        )
        m_cat.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True, verbose=False)
        pc = m_cat.predict_proba(X_va)[:, 1]
        oof_cat[va_idx] = pc
        test_cat += m_cat.predict_proba(X_te)[:, 1] / N_SPLITS
        ac = float(roc_auc_score(y_va, pc))
        cat_folds.append(ac)
        print(f"  [CAT] AUC={ac:.5f} (best_iter={m_cat.get_best_iteration()}) | fold time={time.time()-tf:.1f}s", flush=True)

    # Save raw OOF and test predictions
    np.save(OUT_DIR / "oof_xgb.npy", oof_xgb)
    np.save(OUT_DIR / "test_xgb.npy", test_xgb)
    np.save(OUT_DIR / "oof_lgb.npy", oof_lgb)
    np.save(OUT_DIR / "test_lgb.npy", test_lgb)
    np.save(OUT_DIR / "oof_cat.npy", oof_cat)
    np.save(OUT_DIR / "test_cat.npy", test_cat)

    auc_xgb = float(roc_auc_score(y, oof_xgb))
    auc_lgb = float(roc_auc_score(y, oof_lgb))
    auc_cat = float(roc_auc_score(y, oof_cat))

    print("\n================ OOF SUMMARY ================", flush=True)
    print(f"  XGBoost  5-fold OOF AUC: {auc_xgb:.5f} | folds={[round(v, 5) for v in xgb_folds]}", flush=True)
    print(f"  LightGBM 5-fold OOF AUC: {auc_lgb:.5f} | folds={[round(v, 5) for v in lgb_folds]}", flush=True)
    print(f"  CatBoost 5-fold OOF AUC: {auc_cat:.5f} | folds={[round(v, 5) for v in cat_folds]}", flush=True)

    # Simple average
    oof_avg = (oof_xgb + oof_lgb + oof_cat) / 3.0
    test_avg = (test_xgb + test_lgb + test_cat) / 3.0
    auc_avg = float(roc_auc_score(y, oof_avg))

    # Optimize probability weights
    def neg_auc(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, 1.0)
        if w.sum() == 0:
            return 0.0
        w = w / w.sum()
        pred = w[0] * oof_xgb + w[1] * oof_lgb + w[2] * oof_cat
        return -float(roc_auc_score(y, pred))

    res_prob = minimize(neg_auc, x0=[0.4, 0.4, 0.2], method="Nelder-Mead")
    wp = np.clip(res_prob.x, 0.0, 1.0)
    wp = wp / wp.sum()
    oof_wp = wp[0] * oof_xgb + wp[1] * oof_lgb + wp[2] * oof_cat
    test_wp = wp[0] * test_xgb + wp[1] * test_lgb + wp[2] * test_cat
    auc_wp = float(roc_auc_score(y, oof_wp))

    # Optimize logit-space weights
    eps = 1e-6
    lx = logit(np.clip(oof_xgb, eps, 1 - eps))
    ll = logit(np.clip(oof_lgb, eps, 1 - eps))
    lc = logit(np.clip(oof_cat, eps, 1 - eps))
    tx = logit(np.clip(test_xgb, eps, 1 - eps))
    tl = logit(np.clip(test_lgb, eps, 1 - eps))
    tc = logit(np.clip(test_cat, eps, 1 - eps))

    def neg_auc_logit(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, 1.0)
        if w.sum() == 0:
            return 0.0
        w = w / w.sum()
        pred = expit(w[0] * lx + w[1] * ll + w[2] * lc)
        return -float(roc_auc_score(y, pred))

    res_logit = minimize(neg_auc_logit, x0=[0.4, 0.4, 0.2], method="Nelder-Mead")
    wl = np.clip(res_logit.x, 0.0, 1.0)
    wl = wl / wl.sum()
    oof_wl = expit(wl[0] * lx + wl[1] * ll + wl[2] * lc)
    test_wl = expit(wl[0] * tx + wl[1] * tl + wl[2] * tc)
    auc_wl = float(roc_auc_score(y, oof_wl))

    # Rank average
    oof_rk = (rankdata(oof_xgb) + rankdata(oof_lgb) + rankdata(oof_cat)) / (3.0 * len(y))
    test_rk = (rankdata(test_xgb) + rankdata(test_lgb) + rankdata(test_cat)) / (3.0 * len(test_ids))
    auc_rk = float(roc_auc_score(y, oof_rk))

    print(f"\n  Equal-weight Prob Blend AUC : {auc_avg:.5f}", flush=True)
    print(f"  Opt Prob Blend AUC          : {auc_wp:.5f} | weights={np.round(wp, 3).tolist()}", flush=True)
    print(f"  Opt Logit Blend AUC         : {auc_wl:.5f} | weights={np.round(wl, 3).tolist()}", flush=True)
    print(f"  Equal-weight Rank Blend AUC : {auc_rk:.5f}", flush=True)

    blends = {
        "prob_weighted": (auc_wp, test_wp, wp.tolist()),
        "logit_weighted": (auc_wl, test_wl, wl.tolist()),
        "prob_equal": (auc_avg, test_avg, [1 / 3, 1 / 3, 1 / 3]),
        "rank_equal": (auc_rk, test_rk, [1 / 3, 1 / 3, 1 / 3]),
    }
    best_name = max(blends, key=lambda k: blends[k][0])
    best_auc, best_test, best_weights = blends[best_name]

    sub_path = OUT_DIR / "submission_ensemble_969.csv"
    pd.DataFrame({ID_COL: test_ids, TARGET: best_test}).to_csv(sub_path, index=False)

    summary = {
        "n_features_total": int(X_base.shape[1] + len(te_cols)),
        "single_models_oof_auc": {
            "xgboost": round(auc_xgb, 5),
            "lightgbm": round(auc_lgb, 5),
            "catboost": round(auc_cat, 5),
        },
        "fold_aucs": {
            "xgboost": [round(v, 5) for v in xgb_folds],
            "lightgbm": [round(v, 5) for v in lgb_folds],
            "catboost": [round(v, 5) for v in cat_folds],
        },
        "blends_oof_auc": {k: round(v[0], 5) for k, v in blends.items()},
        "best_blend": best_name,
        "best_blend_weights_xgb_lgb_cat": [round(w, 4) for w in best_weights],
        "best_oof_auc": round(best_auc, 5),
        "elapsed_seconds": round(time.time() - t0, 1),
        "submission_path": str(sub_path),
    }
    (OUT_DIR / "ensemble_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n==> BEST BLEND: {best_name} | 5-fold OOF ROC-AUC = {best_auc:.5f}", flush=True)
    print(f"Saved submission to: {sub_path} (total time {summary['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
