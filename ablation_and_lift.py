"""Controlled 5-fold CatBoost ablation study + business lift table.

1. Computes exact decile / top-K% buyer capture (lift) table from saved OOF
   predictions (single cat_d8_rich and the 4-model active blend).
2. Runs a clean 4-stage cumulative ablation using the EXACT same CatBoost
   config and exact same 5-fold StratifiedKFold:
     Stage 1: raw       (cleaned base features)
     Stage 2: dates_cnt (+ calendar features + row/group counts)
     Stage 3: ab_diffs  (+ A-B & near-duplicate differences)
     Stage 4: full      (+ frequency encoding + leak-free OOF target encoding)

Saves artifacts_ensemble/ablation_and_lift.json (relative paths only).
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from features import TARGET, build_ablation_matrices, compute_oof_target_encoding

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent
OUT_DIR = DATA_DIR / "artifacts_ensemble"
BACKUP_DIR = OUT_DIR / "saved_096859_096825"
N_SPLITS = 5
RANDOM_STATE = 42


def compute_lift_table(y: np.ndarray, preds: np.ndarray) -> list[dict]:
    """Compute cumulative buyer capture rate and lift for top-K% of scored quotes."""
    order = np.argsort(-preds)
    y_sorted = y[order]
    n = len(y)
    total_buyers = float(y.sum())
    base_rate = total_buyers / n
    rows = []
    for pct in [10, 20, 30, 50]:
        k = int(round(n * pct / 100.0))
        buyers_in_k = float(y_sorted[:k].sum())
        capture = buyers_in_k / total_buyers
        conv_rate = buyers_in_k / k
        lift = conv_rate / base_rate
        rows.append(
            {
                "top_pct": pct,
                "n_quotes": k,
                "buyers_captured": int(buyers_in_k),
                "buyer_share_pct": round(capture * 100.0, 2),
                "conversion_rate_pct": round(conv_rate * 100.0, 2),
                "lift": round(lift, 2),
            }
        )
    return rows


def run_stage_cv(
    train_raw: pd.DataFrame,
    stage: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, list[float], int]:
    t0 = time.time()
    X_base, y, cat_str, te_cols = build_ablation_matrices(train_raw, stage=stage)
    oof = np.zeros(len(y), dtype=np.float64)
    fold_aucs: list[float] = []

    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        if stage == "full" and te_cols:
            te_tr, te_va = compute_oof_target_encoding(
                cat_str.iloc[tr_idx].reset_index(drop=True),
                y.iloc[tr_idx].reset_index(drop=True),
                cat_str.iloc[va_idx].reset_index(drop=True),
                te_cols,
                smoothing=20.0,
                random_state=RANDOM_STATE,
            )
            X_tr = pd.concat([X_base.iloc[tr_idx].reset_index(drop=True), te_tr], axis=1)
            X_va = pd.concat([X_base.iloc[va_idx].reset_index(drop=True), te_va], axis=1)
        else:
            X_tr = X_base.iloc[tr_idx]
            X_va = X_base.iloc[va_idx]

        y_tr = y.iloc[tr_idx]
        y_va = y.iloc[va_idx]

        model = CatBoostClassifier(
            iterations=4000,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            eval_metric="AUC",
            task_type="GPU",
            random_seed=RANDOM_STATE + fold,
            early_stopping_rounds=120,
            verbose=False,
        )
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True, verbose=False)
        pv = model.predict_proba(X_va)[:, 1]
        oof[va_idx] = pv
        fold_aucs.append(float(roc_auc_score(y_va, pv)))

    overall = float(roc_auc_score(y, oof))
    n_feats = X_base.shape[1] + len(te_cols)
    print(
        f"  [{stage:10s}] cols={n_feats:3d} | 5-fold OOF AUC={overall:.5f} | "
        f"folds={[round(v, 5) for v in fold_aucs]} | {time.time()-t0:.1f}s",
        flush=True,
    )
    return overall, fold_aucs, n_feats


def main() -> None:
    print("Loading train.csv.zip ...", flush=True)
    train_raw = pd.read_csv(DATA_DIR / "train.csv.zip")
    y = train_raw[TARGET].astype(int).to_numpy()

    # 1. Business lift tables from saved OOF predictions
    print("\n=== BUSINESS LIFT TABLE (from saved 5-fold OOF predictions) ===", flush=True)
    oof_cat_d8 = np.load(BACKUP_DIR / "oof_cat_d8_rich.npy")
    oof_cat_d6 = np.load(BACKUP_DIR / "oof_cat.npy")
    oof_lgb = np.load(BACKUP_DIR / "oof_lgb.npy")
    oof_xgb = np.load(BACKUP_DIR / "oof_xgb.npy")
    oof_blend = 0.522 * oof_cat_d8 + 0.260 * oof_cat_d6 + 0.131 * oof_lgb + 0.087 * oof_xgb

    lift_cat_d8 = compute_lift_table(y, oof_cat_d8)
    lift_blend = compute_lift_table(y, oof_blend)
    print(f"Base conversion rate: {y.mean()*100:.2f}% ({int(y.sum()):,} buyers / {len(y):,} quotes)", flush=True)
    print("Single CatBoost-d8 OOF AUC:", round(float(roc_auc_score(y, oof_cat_d8)), 5), flush=True)
    for r in lift_cat_d8:
        print(
            f"  Top {r['top_pct']:2d}% ({r['n_quotes']:6,d} quotes): "
            f"{r['buyer_share_pct']:5.2f}% of buyers captured | conv={r['conversion_rate_pct']:5.2f}% | lift={r['lift']:.2f}x",
            flush=True,
        )
    print("4-Model Blend OOF AUC:", round(float(roc_auc_score(y, oof_blend)), 5), flush=True)
    for r in lift_blend:
        print(
            f"  Top {r['top_pct']:2d}% ({r['n_quotes']:6,d} quotes): "
            f"{r['buyer_share_pct']:5.2f}% of buyers captured | conv={r['conversion_rate_pct']:5.2f}% | lift={r['lift']:.2f}x",
            flush=True,
        )

    # 2. Controlled 5-fold cumulative ablation with exact same CatBoost config
    print("\n=== CONTROLLED 5-FOLD CATBOOST ABLATION (depth=6, lr=0.04, GPU) ===", flush=True)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(train_raw, y))

    ablation_results = []
    prev_auc = None
    for stage in ["raw", "dates_cnt", "ab_diffs", "full"]:
        auc, folds, n_feats = run_stage_cv(train_raw, stage, splits)
        delta = 0.0 if prev_auc is None else auc - prev_auc
        ablation_results.append(
            {
                "stage": stage,
                "n_features": n_feats,
                "oof_roc_auc": round(auc, 5),
                "delta_vs_prev": round(delta, 5),
                "fold_aucs": [round(v, 5) for v in folds],
            }
        )
        prev_auc = auc

    out = {
        "base_conversion_rate_pct": round(float(y.mean() * 100.0), 2),
        "n_quotes": int(len(y)),
        "n_buyers": int(y.sum()),
        "lift_single_cat_d8": lift_cat_d8,
        "lift_4model_blend": lift_blend,
        "ablation_config": {
            "model": "CatBoostClassifier",
            "depth": 6,
            "learning_rate": 0.04,
            "l2_leaf_reg": 5.0,
            "iterations": 4000,
            "early_stopping_rounds": 120,
            "cv": "5-fold StratifiedKFold (seed=42)",
        },
        "ablation_results": ablation_results,
    }
    out_path = OUT_DIR / "ablation_and_lift.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
