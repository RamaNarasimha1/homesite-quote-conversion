"""Step 2: Tune XGBoost with Optuna + 5-fold Stratified CV on the 30-column dataset.

Reads:
  - artifacts_30cols/train_30.csv
  - artifacts_30cols/test_30.csv

Writes:
  - artifacts_30cols/xgb30_tuning_results.json
  - artifacts_30cols/submission_xgb30_tuned.csv
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

OUT_DIR = Path(__file__).parent / "artifacts_30cols"
ID_COL = "QuoteNumber"
TARGET = "QuoteConversion_Flag"
RANDOM_STATE = 42
N_TRIALS = 25


def run_cv(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict,
    n_splits: int = 5,
    X_test: pd.DataFrame | None = None,
    n_estimators: int = 1200,
    early_stopping_rounds: int = 40,
) -> tuple[float, list[float], np.ndarray | None]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(X), dtype=np.float64)
    fold_aucs: list[float] = []
    test_preds = np.zeros(len(X_test), dtype=np.float64) if X_test is not None else None

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        model = xgb.XGBClassifier(
            **params,
            n_estimators=n_estimators,
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=early_stopping_rounds,
            random_state=RANDOM_STATE + fold,
            n_jobs=-1,
        )
        model.fit(
            X.iloc[tr_idx],
            y.iloc[tr_idx],
            eval_set=[(X.iloc[va_idx], y.iloc[va_idx])],
            verbose=False,
        )
        preds = model.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = preds
        fold_auc = float(roc_auc_score(y.iloc[va_idx], preds))
        fold_aucs.append(fold_auc)
        if test_preds is not None and X_test is not None:
            test_preds += model.predict_proba(X_test)[:, 1] / n_splits

    overall_auc = float(roc_auc_score(y, oof))
    return overall_auc, fold_aucs, test_preds


def main() -> None:
    t0 = time.time()
    train_df = pd.read_csv(OUT_DIR / "train_30.csv")
    test_df = pd.read_csv(OUT_DIR / "test_30.csv")

    feature_cols = [c for c in train_df.columns if c not in (ID_COL, TARGET)]
    X = train_df[feature_cols]
    y = train_df[TARGET].astype(int)
    X_test = test_df[feature_cols]

    print(f"Loaded train_30.csv: {X.shape}, test_30.csv: {X_test.shape}")

    # Baseline untuned XGBoost (same defaults as Step 1, 5-fold CV)
    baseline_params = {
        "max_depth": 6,
        "learning_rate": 0.06,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    }
    print("\n[1/3] Running untuned baseline XGBoost (5-fold CV) ...")
    base_auc, base_folds, _ = run_cv(X, y, baseline_params, n_splits=5, n_estimators=600, early_stopping_rounds=30)
    print(f"  Untuned 5-fold OOF ROC-AUC: {base_auc:.5f} | folds={[round(a, 5) for a in base_folds]}")

    # Optuna tuning using 3-fold CV for fast exploration
    print(f"\n[2/3] Tuning XGBoost with Optuna ({N_TRIALS} trials, 3-fold CV) ...")
    skf_tune = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf_tune.split(X, y))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 2.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
        }
        scores = []
        for fold, (tr_idx, va_idx) in enumerate(splits):
            model = xgb.XGBClassifier(
                **params,
                n_estimators=700,
                tree_method="hist",
                eval_metric="auc",
                early_stopping_rounds=30,
                random_state=RANDOM_STATE + fold,
                n_jobs=-1,
            )
            model.fit(
                X.iloc[tr_idx],
                y.iloc[tr_idx],
                eval_set=[(X.iloc[va_idx], y.iloc[va_idx])],
                verbose=False,
            )
            preds = model.predict_proba(X.iloc[va_idx])[:, 1]
            scores.append(roc_auc_score(y.iloc[va_idx], preds))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.enqueue_trial(
        {
            "max_depth": 6,
            "learning_rate": 0.05,
            "min_child_weight": 3.0,
            "subsample": 0.85,
            "colsample_bytree": 0.8,
            "gamma": 0.0,
            "reg_alpha": 0.01,
            "reg_lambda": 1.0,
        }
    )
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    best_params = study.best_params
    print(f"  Best 3-fold tuning AUC: {study.best_value:.5f}")
    print(f"  Best params: {json.dumps(best_params, indent=2)}")

    # Final 5-fold CV with best params + test predictions
    print("\n[3/3] Evaluating tuned XGBoost (5-fold CV) and generating test predictions ...")
    tuned_auc, tuned_folds, test_preds = run_cv(
        X, y, best_params, n_splits=5, X_test=X_test, n_estimators=1800, early_stopping_rounds=50
    )
    gain = tuned_auc - base_auc
    print(f"  Tuned   5-fold OOF ROC-AUC: {tuned_auc:.5f} | folds={[round(a, 5) for a in tuned_folds]}")
    print(f"  Improvement over untuned  : {gain:+.5f}")

    # Save submission
    sub_path = OUT_DIR / "submission_xgb30_tuned.csv"
    sub = pd.DataFrame({ID_COL: test_df[ID_COL].values, TARGET: test_preds})
    sub.to_csv(sub_path, index=False)

    # Save summary JSON
    results = {
        "n_features": len(feature_cols),
        "features": feature_cols,
        "untuned_5fold_oof_auc": round(base_auc, 5),
        "untuned_fold_aucs": [round(a, 5) for a in base_folds],
        "optuna_trials": N_TRIALS,
        "optuna_best_3fold_auc": round(float(study.best_value), 5),
        "best_params": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in best_params.items()},
        "tuned_5fold_oof_auc": round(tuned_auc, 5),
        "tuned_fold_aucs": [round(a, 5) for a in tuned_folds],
        "auc_gain_vs_untuned": round(gain, 5),
        "elapsed_seconds": round(time.time() - t0, 1),
        "submission_path": str(sub_path),
    }
    (OUT_DIR / "xgb30_tuning_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved tuning results and submission to {OUT_DIR} in {results['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
