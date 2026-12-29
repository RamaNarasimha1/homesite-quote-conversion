"""Round 2 boost: Native-categorical CatBoost (depth=7 & depth=8, GPU) + 5-model blend.

Reuses Round 1 saved OOF/test predictions (oof_xgb, oof_lgb, oof_cat) from
artifacts_ensemble/ and adds two stronger CatBoost models that receive the
raw string categoricals + engineered numeric features natively.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent
OUT_DIR = DATA_DIR / "artifacts_ensemble"
TARGET = "QuoteConversion_Flag"
ID_COL = "QuoteNumber"
DATE_COL = "Original_Quote_Date"
N_SPLITS = 5
RANDOM_STATE = 42
CONST_COLS = ["PropertyField6", "GeographicField10A"]


def build_native_cat_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[str]]:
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

    # Clean whitespace in object columns (KEEP AS STRINGS for CatBoost!)
    obj_cols = full.select_dtypes(include="object").columns.tolist()
    for c in obj_cols:
        s = full[c].astype(str).str.strip()
        full[c] = s.where(full[c].notna() & (s != ""), other="__MISSING__")

    num_cols = [c for c in full.columns if c not in obj_cols and not c.startswith("Quote_")]
    num_arr = full[num_cols].to_numpy(dtype=np.float32)
    new_cols: dict[str, np.ndarray] = {}
    new_cols["row_nan_count"] = np.isnan(num_arr).sum(axis=1).astype(np.float32)
    new_cols["row_neg1_count"] = (num_arr == -1).sum(axis=1).astype(np.float32)
    new_cols["row_zero_count"] = (num_arr == 0).sum(axis=1).astype(np.float32)

    for pfx in ["GeographicField", "PersonalField", "PropertyField", "SalesField", "CoverageField"]:
        gcols = [c for c in num_cols if c.startswith(pfx)]
        if gcols:
            garr = full[gcols].to_numpy(dtype=np.float32)
            new_cols[f"neg1_cnt_{pfx}"] = (garr == -1).sum(axis=1).astype(np.float32)
            new_cols[f"zero_cnt_{pfx}"] = (garr == 0).sum(axis=1).astype(np.float32)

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

    # Extra golden Homesite numeric features: group mean/std of Property/Sales/Personal non-missing signals
    for c in ["PropertyField37", "PropertyField34", "PropertyField35", "PropertyField29"]:
        if c in full.columns and c not in obj_cols:
            new_cols[f"isna_{c}"] = full[c].isna().astype(np.float32).to_numpy()

    # Pass explicit string interaction columns natively to CatBoost!
    inter_defs = [
        ("Field6", "CoverageField8"),
        ("Field6", "GeographicField64"),
        ("SalesField7", "PropertyField37"),
        ("PersonalField16", "PersonalField17"),
        ("PropertyField37", "PropertyField34"),
        ("Field6", "SalesField7"),
        ("CoverageField8", "CoverageField9"),
        ("PersonalField18", "PersonalField19"),
        ("GeographicField64", "PropertyField37"),
    ]
    cat_cols = list(obj_cols)
    str_new: dict[str, pd.Series] = {}
    for c1, c2 in inter_defs:
        if c1 in full.columns and c2 in full.columns:
            name = f"catint_{c1}_{c2}"
            str_new[name] = full[c1].astype(str) + "_" + full[c2].astype(str)
            cat_cols.append(name)

    # Add frequency encoding for native categorical columns
    for c in obj_cols:
        vc = full[c].value_counts(dropna=False)
        new_cols[f"freq_{c}"] = full[c].map(vc).astype(np.float32).to_numpy()

    # Also treat key low-cardinality binary/code columns as numeric + keep string copy for native CatBoost interactions
    eng_df = pd.DataFrame({**new_cols, **str_new}, index=full.index)
    full = pd.concat([full, eng_df], axis=1)

    for c in full.columns:
        if c in cat_cols:
            full[c] = full[c].astype(str)
        elif full[c].dtype == np.float64:
            full[c] = full[c].astype(np.float32)

    X_tr = full.iloc[:n_train].reset_index(drop=True)
    X_te = full.iloc[n_train:].reset_index(drop=True)
    return X_tr, X_te, y, cat_cols


def run_cat_cv(
    X_tr: pd.DataFrame,
    y: pd.Series,
    X_te: pd.DataFrame,
    cat_cols: list[str],
    depth: int,
    learning_rate: float,
    l2_leaf_reg: float,
    iterations: int,
    seed_offset: int,
    tag: str,
) -> tuple[np.ndarray, np.ndarray, float, list[float]]:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(X_tr), dtype=np.float64)
    test_pred = np.zeros(len(X_te), dtype=np.float64)
    fold_aucs: list[float] = []

    te_pool = Pool(X_te, cat_features=cat_cols)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y), start=1):
        tf = time.time()
        tr_pool = Pool(X_tr.iloc[tr_idx], y.iloc[tr_idx], cat_features=cat_cols)
        va_pool = Pool(X_tr.iloc[va_idx], y.iloc[va_idx], cat_features=cat_cols)

        model = CatBoostClassifier(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            border_count=128,
            eval_metric="AUC",
            task_type="GPU",
            random_seed=RANDOM_STATE + seed_offset + fold,
            early_stopping_rounds=250,
            verbose=False,
        )
        model.fit(tr_pool, eval_set=va_pool, use_best_model=True, verbose=False)
        pv = model.predict_proba(va_pool)[:, 1]
        oof[va_idx] = pv
        test_pred += model.predict_proba(te_pool)[:, 1] / N_SPLITS
        auc = float(roc_auc_score(y.iloc[va_idx], pv))
        fold_aucs.append(auc)
        print(
            f"  [{tag}] Fold {fold}/{N_SPLITS} AUC={auc:.5f} (best_iter={model.get_best_iteration()}) | {time.time()-tf:.1f}s",
            flush=True,
        )

    overall = float(roc_auc_score(y, oof))
    print(f"==> [{tag}] 5-fold OOF AUC: {overall:.5f} | folds={[round(v, 5) for v in fold_aucs]}", flush=True)
    return oof, test_pred, overall, fold_aucs


def main() -> None:
    t0 = time.time()
    print("Loading train.csv.zip and test.csv.zip ...", flush=True)
    train_raw = pd.read_csv(DATA_DIR / "train.csv.zip")
    test_raw = pd.read_csv(DATA_DIR / "test.csv.zip")
    test_ids = test_raw[ID_COL].values

    print("Building native-categorical feature matrix ...", flush=True)
    X_tr, X_te, y, cat_cols = build_native_cat_features(train_raw, test_raw)
    print(f"Matrix: train={X_tr.shape}, test={X_te.shape}, native cat_cols={len(cat_cols)}", flush=True)

    # Model 4: CatBoost native cats depth=7
    print("\n--- Training CatBoost Native-Cat (depth=7) ---", flush=True)
    oof_c7, test_c7, auc_c7, folds_c7 = run_cat_cv(
        X_tr, y, X_te, cat_cols,
        depth=7, learning_rate=0.03, l2_leaf_reg=6.0,
        iterations=6500, seed_offset=100, tag="CAT-native-d7",
    )
    np.save(OUT_DIR / "oof_cat_native_d7.npy", oof_c7)
    np.save(OUT_DIR / "test_cat_native_d7.npy", test_c7)

    # Model 5: CatBoost native cats depth=8
    print("\n--- Training CatBoost Native-Cat (depth=8) ---", flush=True)
    oof_c8, test_c8, auc_c8, folds_c8 = run_cat_cv(
        X_tr, y, X_te, cat_cols,
        depth=8, learning_rate=0.025, l2_leaf_reg=10.0,
        iterations=6000, seed_offset=200, tag="CAT-native-d8",
    )
    np.save(OUT_DIR / "oof_cat_native_d8.npy", oof_c8)
    np.save(OUT_DIR / "test_cat_native_d8.npy", test_c8)

    # Load Round 1 predictions
    oof_xgb = np.load(OUT_DIR / "oof_xgb.npy")
    test_xgb = np.load(OUT_DIR / "test_xgb.npy")
    oof_lgb = np.load(OUT_DIR / "oof_lgb.npy")
    test_lgb = np.load(OUT_DIR / "test_lgb.npy")
    oof_c6 = np.load(OUT_DIR / "oof_cat.npy")
    test_c6 = np.load(OUT_DIR / "test_cat.npy")

    names = ["xgb", "lgb", "cat_float_d6", "cat_native_d7", "cat_native_d8"]
    oofs = [oof_xgb, oof_lgb, oof_c6, oof_c7, oof_c8]
    tests = [test_xgb, test_lgb, test_c6, test_c7, test_c8]

    print("\n================ ALL 5 MODELS OOF AUC ================", flush=True)
    for n, o in zip(names, oofs):
        print(f"  {n:15s}: {roc_auc_score(y, o):.5f}", flush=True)

    # Optimize probability blend
    O = np.vstack(oofs)
    T = np.vstack(tests)

    def neg_auc_prob(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, 1.0)
        if w.sum() == 0:
            return 0.0
        w = w / w.sum()
        return -float(roc_auc_score(y, w @ O))

    res_p = minimize(neg_auc_prob, x0=np.array([0.1, 0.1, 0.25, 0.30, 0.25]), method="Nelder-Mead")
    wp = np.clip(res_p.x, 0.0, 1.0)
    wp = wp / wp.sum()
    auc_wp = float(roc_auc_score(y, wp @ O))
    test_wp = wp @ T

    # Optimize logit blend
    eps = 1e-6
    OL = logit(np.clip(O, eps, 1 - eps))
    TL = logit(np.clip(T, eps, 1 - eps))

    def neg_auc_logit(w: np.ndarray) -> float:
        w = np.clip(w, 0.0, 1.0)
        if w.sum() == 0:
            return 0.0
        w = w / w.sum()
        return -float(roc_auc_score(y, expit(w @ OL)))

    res_l = minimize(neg_auc_logit, x0=np.array([0.1, 0.1, 0.25, 0.30, 0.25]), method="Nelder-Mead")
    wl = np.clip(res_l.x, 0.0, 1.0)
    wl = wl / wl.sum()
    auc_wl = float(roc_auc_score(y, expit(wl @ OL)))
    test_wl = expit(wl @ TL)

    print(f"\n  5-model Opt Prob Blend  AUC: {auc_wp:.5f} | weights={dict(zip(names, np.round(wp, 3).tolist()))}", flush=True)
    print(f"  5-model Opt Logit Blend AUC: {auc_wl:.5f} | weights={dict(zip(names, np.round(wl, 3).tolist()))}", flush=True)

    if auc_wl >= auc_wp:
        best_name, best_auc, best_test, best_w = "logit_5model", auc_wl, test_wl, wl
    else:
        best_name, best_auc, best_test, best_w = "prob_5model", auc_wp, test_wp, wp

    sub_path = OUT_DIR / "submission_ensemble_5model.csv"
    pd.DataFrame({ID_COL: test_ids, TARGET: best_test}).to_csv(sub_path, index=False)

    summary = {
        "single_models_oof_auc": {n: round(float(roc_auc_score(y, o)), 5) for n, o in zip(names, oofs)},
        "cat_native_d7_folds": [round(v, 5) for v in folds_c7],
        "cat_native_d8_folds": [round(v, 5) for v in folds_c8],
        "blend_prob_oof_auc": round(auc_wp, 5),
        "blend_logit_oof_auc": round(auc_wl, 5),
        "best_blend": best_name,
        "best_weights": {n: round(float(w), 4) for n, w in zip(names, best_w)},
        "best_oof_auc": round(best_auc, 5),
        "elapsed_seconds": round(time.time() - t0, 1),
        "submission_path": str(sub_path),
    }
    (OUT_DIR / "ensemble_5model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n==> BEST 5-MODEL BLEND: {best_name} | 5-fold OOF ROC-AUC = {best_auc:.5f}", flush=True)
    print(f"Saved: {sub_path} ({summary['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
