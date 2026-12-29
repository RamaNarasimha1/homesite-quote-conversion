"""Step 1: Compare deduplicated Top-30 vs Ward/Complete clustering and export 30-col CSVs.

Saves the winning 30-feature set as:
  - artifacts_30cols/train_30.csv (QuoteNumber, 30 features, QuoteConversion_Flag)
  - artifacts_30cols/test_30.csv  (QuoteNumber, 30 features)
  - artifacts_30cols/selected_30_features.json
  - artifacts_30cols/dedup_comparison.json
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings("ignore", category=FutureWarning)

DATA_DIR = Path(__file__).parent
OUT_DIR = DATA_DIR / "artifacts_30cols"
TARGET = "QuoteConversion_Flag"
ID_COL = "QuoteNumber"
DATE_COL = "Original_Quote_Date"
N_FEATURES = 30
CORR_THRESHOLD = 0.90
RANDOM_STATE = 42


def clean_features(df: pd.DataFrame, const_cols_to_drop: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    dt = pd.to_datetime(df[DATE_COL])
    df["Quote_Year"] = dt.dt.year
    df["Quote_Month"] = dt.dt.month
    df["Quote_Day"] = dt.dt.day
    df["Quote_Weekday"] = dt.dt.weekday
    df["Quote_DayOfYear"] = dt.dt.dayofyear

    drop_cols = [c for c in [ID_COL, DATE_COL, TARGET] if c in df.columns]
    X = df.drop(columns=drop_cols)

    if "Field10" in X.columns:
        X["Field10"] = X["Field10"].astype(str).str.replace(",", "", regex=False).astype(float)

    obj_cols = X.select_dtypes(include="object").columns.tolist()
    for c in obj_cols:
        s = X[c].astype(str).str.strip()
        X[c] = s.where(X[c].notna() & (s != ""), other=np.nan)

    if const_cols_to_drop is None:
        const_cols_to_drop = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    X = X.drop(columns=[c for c in const_cols_to_drop if c in X.columns])
    obj_cols = [c for c in obj_cols if c not in const_cols_to_drop]
    return X, obj_cols


def fit_cat_mappings(X_tr: pd.DataFrame, obj_cols: list[str]) -> dict[str, dict[str, int]]:
    mappings: dict[str, dict[str, int]] = {}
    for c in obj_cols:
        cats = sorted(X_tr[c].dropna().unique().tolist())
        mappings[c] = {v: i for i, v in enumerate(cats)}
    return mappings


def apply_cat_mappings(X: pd.DataFrame, mappings: dict[str, dict[str, int]]) -> pd.DataFrame:
    out = X.copy()
    for c, mp in mappings.items():
        if c in out.columns:
            out[c] = out[c].map(mp).fillna(-1).astype(np.float32)
    return out


def eval_xgb(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
    n_estimators: int = 350,
) -> tuple[float, xgb.XGBClassifier]:
    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=6,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="auc",
        early_stopping_rounds=25,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    preds = model.predict_proba(X_va)[:, 1]
    return float(roc_auc_score(y_va, preds)), model


def select_dedup_top_k(
    ranked_features: list[str],
    corr_df: pd.DataFrame,
    k: int = N_FEATURES,
    corr_threshold: float = CORR_THRESHOLD,
) -> tuple[list[str], list[tuple[str, str, float]]]:
    """Greedy deduplication down the XGBoost importance list."""
    selected: list[str] = []
    skipped: list[tuple[str, str, float]] = []
    for feat in ranked_features:
        if len(selected) >= k:
            break
        if feat not in corr_df.columns:
            continue
        is_dup = False
        for s in selected:
            r = float(corr_df.at[feat, s])
            if r >= corr_threshold:
                skipped.append((feat, s, round(r, 4)))
                is_dup = True
                break
        if not is_dup:
            selected.append(feat)
    return selected, skipped


def select_by_linkage(
    X_sample: pd.DataFrame,
    gain_series: pd.Series,
    method: str,
    n_clusters: int = N_FEATURES,
) -> tuple[list[str], dict[int, int]]:
    valid_cols = [c for c in X_sample.columns if X_sample[c].nunique() > 1]
    Xs = X_sample[valid_cols].copy()

    if method == "ward":
        sc = StandardScaler()
        arr = sc.fit_transform(Xs.to_numpy(dtype=np.float32)).T  # (n_features, n_samples)
        Z = linkage(arr, method="ward")
    else:
        corr = Xs.corr(method="spearman").abs().fillna(0.0).to_numpy()
        np.fill_diagonal(corr, 1.0)
        dist = np.clip(1.0 - corr, 0.0, 1.0)
        dist = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist, 0.0)
        Z = linkage(squareform(dist, checks=False), method=method)

    labels = fcluster(Z, t=n_clusters, criterion="maxclust")
    cdf = pd.DataFrame(
        {
            "feature": valid_cols,
            "cluster": labels,
            "xgb_gain": [float(gain_series.get(c, 0.0)) for c in valid_cols],
        }
    )
    selected = (
        cdf.sort_values(["cluster", "xgb_gain"], ascending=[True, False])
        .groupby("cluster", as_index=False)
        .first()
        .sort_values("xgb_gain", ascending=False)["feature"]
        .tolist()
    )
    sizes = cdf["cluster"].value_counts().head(5).to_dict()
    return selected, {int(k): int(v) for k, v in sizes.items()}


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    print("Loading train.csv.zip ...")
    train_raw = pd.read_csv(DATA_DIR / "train.csv.zip")
    y = train_raw[TARGET].astype(int)
    train_ids = train_raw[ID_COL].copy()

    const_cols = ["PropertyField6", "GeographicField10A"]
    X_raw, obj_cols = clean_features(train_raw, const_cols_to_drop=const_cols)

    # Split 80/20 stratified
    X_tr_raw, X_va_raw, y_tr, y_va = train_test_split(
        X_raw, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    mp_split = fit_cat_mappings(X_tr_raw, obj_cols)
    X_tr = apply_cat_mappings(X_tr_raw, mp_split)
    X_va = apply_cat_mappings(X_va_raw, mp_split)

    # Load previous XGB gain ranking (or compute fresh if missing)
    gain_csv = OUT_DIR / "xgb_feature_importance_gain.csv"
    if gain_csv.exists():
        gain_df = pd.read_csv(gain_csv, index_col=0)
        gain_series = gain_df["xgb_gain"].sort_values(ascending=False)
        ranked_features = [c for c in gain_series.index if c in X_tr.columns]
    else:
        _, full_model = eval_xgb(X_tr, y_tr, X_va, y_va)
        scores = full_model.get_booster().get_score(importance_type="gain")
        gain_series = pd.Series({c: scores.get(c, 0.0) for c in X_tr.columns}).sort_values(ascending=False)
        ranked_features = gain_series.index.tolist()

    # Compute |Spearman| correlation matrix on train sample (40k rows)
    print("Computing Spearman correlation matrix on 40,000 train rows ...")
    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.choice(len(X_tr), size=min(40000, len(X_tr)), replace=False)
    Xs = X_tr.iloc[idx].fillna(X_tr.median())

    # Full correlation for clustering & top-100 correlation for greedy dedup
    corr_full = Xs.corr(method="spearman").abs().fillna(0.0)

    # 1. Raw Top-30 XGBoost
    top30_raw = ranked_features[:N_FEATURES]
    auc_raw, _ = eval_xgb(X_tr[top30_raw], y_tr, X_va[top30_raw], y_va)
    print(f"  [1] xgb_top30_raw       : val ROC-AUC = {auc_raw:.5f}")

    # 2. Deduplicated Top-30 XGBoost (|Spearman| < 0.90)
    top30_dedup, skipped_pairs = select_dedup_top_k(ranked_features, corr_full, k=N_FEATURES, corr_threshold=CORR_THRESHOLD)
    auc_dedup, _ = eval_xgb(X_tr[top30_dedup], y_tr, X_va[top30_dedup], y_va)
    print(f"  [2] xgb_top30_dedup(0.9): val ROC-AUC = {auc_dedup:.5f} | skipped {len(skipped_pairs)} redundant features:")
    for feat, kept, r in skipped_pairs[:10]:
        print(f"        skipped {feat} (|r|={r} with {kept})")

    # 3. Complete-linkage clustering -> 30 clusters -> best XGB gain per cluster
    print("Running complete-linkage clustering ...")
    top30_complete, sizes_complete = select_by_linkage(Xs, gain_series, method="complete", n_clusters=N_FEATURES)
    auc_complete, _ = eval_xgb(X_tr[top30_complete], y_tr, X_va[top30_complete], y_va)
    print(f"  [3] complete_cluster_30 : val ROC-AUC = {auc_complete:.5f} | top cluster sizes={sizes_complete}")

    # 4. Ward clustering -> 30 clusters -> best XGB gain per cluster
    print("Running Ward clustering (on 10k rows for speed) ...")
    Xs_ward = Xs.iloc[:10000]
    top30_ward, sizes_ward = select_by_linkage(Xs_ward, gain_series, method="ward", n_clusters=N_FEATURES)
    auc_ward, _ = eval_xgb(X_tr[top30_ward], y_tr, X_va[top30_ward], y_va)
    print(f"  [4] ward_cluster_30     : val ROC-AUC = {auc_ward:.5f} | top cluster sizes={sizes_ward}")

    candidates = {
        "xgb_top30_raw": {"auc": auc_raw, "features": top30_raw},
        "xgb_top30_dedup_0.90": {"auc": auc_dedup, "features": top30_dedup},
        "complete_cluster_30": {"auc": auc_complete, "features": top30_complete},
        "ward_cluster_30": {"auc": auc_ward, "features": top30_ward},
    }
    winner_name = max(candidates, key=lambda k: candidates[k]["auc"])
    winner_feats = candidates[winner_name]["features"]
    winner_auc = candidates[winner_name]["auc"]

    # Prefer dedup if within 0.0005 of raw (cleaner, no collinear pairs)
    if winner_name == "xgb_top30_raw" and (auc_raw - auc_dedup) <= 0.0005:
        winner_name = "xgb_top30_dedup_0.90"
        winner_feats = top30_dedup
        winner_auc = auc_dedup

    print(f"\n==> Selected winner: {winner_name} (val ROC-AUC={winner_auc:.5f})")
    print("Selected 30 features:", winner_feats)

    # Save comparison report
    comp = {
        "results": {k: {"val_roc_auc": round(v["auc"], 5), "n_features": len(v["features"])} for k, v in candidates.items()},
        "selected_method": winner_name,
        "selected_30_features": winner_feats,
        "skipped_redundant_pairs": [
            {"skipped": f, "kept_instead": s, "abs_spearman": r} for f, s, r in skipped_pairs
        ],
        "cluster_sizes_top5": {"complete": sizes_complete, "ward": sizes_ward},
    }
    (OUT_DIR / "dedup_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    # Export full train_30.csv and test_30.csv encoded with FULL train mappings
    print("\nExporting train_30.csv and test_30.csv ...")
    full_obj_cols = [c for c in obj_cols if c in winner_feats]
    full_mp = fit_cat_mappings(X_raw[winner_feats], full_obj_cols)
    X_train_30 = apply_cat_mappings(X_raw[winner_feats], full_mp)
    X_train_30.insert(0, ID_COL, train_ids.values)
    X_train_30[TARGET] = y.values
    X_train_30.to_csv(OUT_DIR / "train_30.csv", index=False)

    test_raw = pd.read_csv(DATA_DIR / "test.csv.zip")
    test_ids = test_raw[ID_COL].copy()
    X_test_clean, _ = clean_features(test_raw, const_cols_to_drop=const_cols)
    X_test_30 = apply_cat_mappings(X_test_clean[winner_feats], full_mp)
    X_test_30.insert(0, ID_COL, test_ids.values)
    X_test_30.to_csv(OUT_DIR / "test_30.csv", index=False)

    meta = {
        "selected_method": winner_name,
        "val_roc_auc": round(winner_auc, 5),
        "features": winner_feats,
        "categorical_features": full_obj_cols,
        "categorical_mappings": full_mp,
    }
    (OUT_DIR / "selected_30_features.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved: train_30.csv {X_train_30.shape}, test_30.csv {X_test_30.shape}")


if __name__ == "__main__":
    main()
