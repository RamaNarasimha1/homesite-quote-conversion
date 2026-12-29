"""Compare 3 ways to reduce the Homesite dataset (299 cols) to 30 features.

Methods compared on the exact same stratified 80/20 split (ROC-AUC with XGBoost):
  0. Full baseline (all cleaned features + date parts)
  1. Hierarchical feature clustering (30 clusters -> 1 best original feature each)
  2. PCA (30 principal components after imputation + standardization)
  3. XGBoost gain importance (top 30 original features)

All feature-selection, clustering, scaling, encoding, and PCA steps are fit
on the training split only to avoid data leakage.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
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
RANDOM_STATE = 42


def load_and_clean(csv_zip_path: Path) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    df = pd.read_csv(csv_zip_path)
    y = df[TARGET].astype(int)

    # Extract calendar features from quote date
    dt = pd.to_datetime(df[DATE_COL])
    df["Quote_Year"] = dt.dt.year
    df["Quote_Month"] = dt.dt.month
    df["Quote_Day"] = dt.dt.day
    df["Quote_Weekday"] = dt.dt.weekday
    df["Quote_DayOfYear"] = dt.dt.dayofyear

    # Drop ID, raw date string, target
    X = df.drop(columns=[ID_COL, DATE_COL, TARGET])

    # Field10 is numeric formatted with commas (e.g. '1,165')
    if "Field10" in X.columns:
        X["Field10"] = X["Field10"].astype(str).str.replace(",", "", regex=False).astype(float)

    # Strip whitespace-only strings (e.g. GeographicField63 has ' ')
    obj_cols = X.select_dtypes(include="object").columns.tolist()
    for c in obj_cols:
        s = X[c].astype(str).str.strip()
        X[c] = s.where(X[c].notna() & (s != ""), other=np.nan)

    # Drop constant columns
    const_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    if const_cols:
        print(f"Dropping constant columns: {const_cols}")
        X = X.drop(columns=const_cols)
        obj_cols = [c for c in obj_cols if c not in const_cols]

    return X, y, obj_cols


def fit_encode_categoricals(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    obj_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Frequency-free ordinal encoding fit on train only (unknown/NaN -> -1)."""
    X_tr = X_train.copy()
    X_va = X_val.copy()
    for c in obj_cols:
        cats = sorted(X_tr[c].dropna().unique().tolist())
        mapping = {v: i for i, v in enumerate(cats)}
        X_tr[c] = X_tr[c].map(mapping).fillna(-1).astype(np.float32)
        X_va[c] = X_va[c].map(mapping).fillna(-1).astype(np.float32)
    return X_tr, X_va


def eval_xgb(
    X_tr: np.ndarray | pd.DataFrame,
    y_tr: pd.Series,
    X_va: np.ndarray | pd.DataFrame,
    y_va: pd.Series,
    n_estimators: int = 350,
    seed: int = RANDOM_STATE,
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
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        verbose=False,
    )
    preds = model.predict_proba(X_va)[:, 1]
    auc = float(roc_auc_score(y_va, preds))
    return auc, model


def select_by_clustering(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    n_clusters: int = N_FEATURES,
    sample_size: int = 40000,
) -> tuple[list[str], pd.DataFrame]:
    """Cluster features by |Spearman| correlation and pick 1 best feature per cluster."""
    rng = np.random.RandomState(RANDOM_STATE)
    if len(X_tr) > sample_size:
        idx = rng.choice(len(X_tr), size=sample_size, replace=False)
        Xs = X_tr.iloc[idx].copy()
        ys = y_tr.iloc[idx].copy()
    else:
        Xs = X_tr.copy()
        ys = y_tr.copy()

    # Fill missing with column median (train sample) just for correlation computation
    Xs = Xs.fillna(Xs.median())

    # Drop any column that became constant inside the sample
    valid_cols = [c for c in Xs.columns if Xs[c].nunique() > 1]
    Xs = Xs[valid_cols]

    # Spearman correlation matrix
    corr = Xs.corr(method="spearman").abs().fillna(0.0).to_numpy()
    np.fill_diagonal(corr, 1.0)
    dist = np.clip(1.0 - corr, 0.0, 1.0)
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)

    Z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z, t=n_clusters, criterion="maxclust")

    # Score each feature by |Spearman correlation with target| on train sample
    target_corr = Xs.apply(lambda col: col.corr(ys, method="spearman")).abs().fillna(0.0)

    cluster_df = pd.DataFrame(
        {
            "feature": valid_cols,
            "cluster": labels,
            "abs_target_spearman": target_corr.values,
        }
    )

    selected = (
        cluster_df.sort_values(["cluster", "abs_target_spearman"], ascending=[True, False])
        .groupby("cluster", as_index=False)
        .first()
        .sort_values("abs_target_spearman", ascending=False)
    )
    return selected["feature"].tolist(), cluster_df


def run_pca_reduction(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    n_components: int = N_FEATURES,
) -> tuple[np.ndarray, np.ndarray, PCA]:
    medians = X_tr.median()
    # Replace -1 sentinels only? Keep -1 as valid category/missing code or impute NaN with median
    X_tr_imp = X_tr.fillna(medians).to_numpy(dtype=np.float32)
    X_va_imp = X_va.fillna(medians).to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_imp)
    X_va_sc = scaler.transform(X_va_imp)

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    Z_tr = pca.fit_transform(X_tr_sc)
    Z_va = pca.transform(X_va_sc)
    return Z_tr, Z_va, pca


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    print("Loading and cleaning train.csv.zip ...")
    X, y, obj_cols = load_and_clean(DATA_DIR / "train.csv.zip")
    print(f"Cleaned feature count: {X.shape[1]} (from 299 total cols incl. ID/target/date)")

    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val = fit_encode_categoricals(X_train_raw, X_val_raw, obj_cols)

    # 0. Full Baseline
    print("\n[0/3] Training FULL baseline XGBoost ...")
    full_auc, full_model = eval_xgb(X_train, y_train, X_val, y_val)
    print(f"  Full ({X_train.shape[1]} features) val ROC-AUC: {full_auc:.5f} (best_iter={full_model.best_iteration})")

    # 1. XGBoost Top-30 by gain importance
    print("\n[1/3] Selecting Top-30 features by XGBoost gain importance ...")
    booster = full_model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    gain_series = pd.Series(
        {c: gain_scores.get(c, 0.0) for c in X_train.columns}
    ).sort_values(ascending=False)
    top30_xgb = gain_series.head(N_FEATURES).index.tolist()
    xgb30_auc, xgb30_model = eval_xgb(X_train[top30_xgb], y_train, X_val[top30_xgb], y_val)
    print(f"  XGBoost Top-30 val ROC-AUC: {xgb30_auc:.5f} (best_iter={xgb30_model.best_iteration})")

    # 2. Hierarchical Feature Clustering -> 30 representative original features
    print("\n[2/3] Running Hierarchical Feature Clustering (|Spearman|) -> 30 clusters ...")
    top30_cluster, cluster_df = select_by_clustering(X_train, y_train, n_clusters=N_FEATURES)
    clust30_auc, clust30_model = eval_xgb(X_train[top30_cluster], y_train, X_val[top30_cluster], y_val)
    print(f"  Clustering 30-col val ROC-AUC: {clust30_auc:.5f} (best_iter={clust30_model.best_iteration})")

    # 3. PCA -> 30 components
    print("\n[3/3] Running PCA -> 30 components ...")
    Z_tr, Z_va, pca = run_pca_reduction(X_train, X_val, n_components=N_FEATURES)
    cum_var = float(pca.explained_variance_ratio_.sum())
    pca30_auc, pca30_model = eval_xgb(Z_tr, y_train, Z_va, y_val)
    print(f"  PCA 30-comp explained variance: {cum_var:.2%}")
    print(f"  PCA 30-comp val ROC-AUC: {pca30_auc:.5f} (best_iter={pca30_model.best_iteration})")

    # Save artifacts
    summary = {
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_features_full": int(X_train.shape[1]),
        "results": {
            "full_baseline": {"n_features": int(X_train.shape[1]), "val_roc_auc": round(full_auc, 5)},
            "xgb_top30": {"n_features": N_FEATURES, "val_roc_auc": round(xgb30_auc, 5)},
            "clustering_30": {"n_features": len(top30_cluster), "val_roc_auc": round(clust30_auc, 5)},
            "pca_30": {
                "n_features": N_FEATURES,
                "val_roc_auc": round(pca30_auc, 5),
                "explained_variance_ratio_sum": round(cum_var, 5),
            },
        },
        "overlap_xgb_vs_clustering": sorted(set(top30_xgb) & set(top30_cluster)),
        "top30_xgb": top30_xgb,
        "top30_clustering": top30_cluster,
    }
    (OUT_DIR / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cluster_df.sort_values(["cluster", "abs_target_spearman"], ascending=[True, False]).to_csv(
        OUT_DIR / "feature_clusters_30.csv", index=False
    )
    gain_series.rename("xgb_gain").to_csv(OUT_DIR / "xgb_feature_importance_gain.csv", header=True)

    # Also save cluster sizes for quick inspection
    print("\n=== SUMMARY ===")
    for name, info in summary["results"].items():
        drop = info["val_roc_auc"] - full_auc
        print(f"  {name:16s} | cols={info['n_features']:3d} | val ROC-AUC={info['val_roc_auc']:.5f} | diff vs full={drop:+.5f}")

    print(f"\nOverlap between XGB Top-30 and Clustering-30: {len(summary['overlap_xgb_vs_clustering'])} features")
    print("  Overlap:", summary["overlap_xgb_vs_clustering"])
    print("\nTop-30 XGBoost Gain features:")
    print(" ", top30_xgb)
    print("\n30 Hierarchical Clustering representative features:")
    print(" ", top30_cluster)
    print("\nLargest cluster sizes:")
    print(cluster_df["cluster"].value_counts().head(10).to_dict())
    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
