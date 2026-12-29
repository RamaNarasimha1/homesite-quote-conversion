# Homesite Quote Conversion

Predicting whether a customer purchases a quoted insurance policy (`QuoteConversion_Flag`) from the Kaggle [Homesite Quote Conversion](https://www.kaggle.com/competitions/homesite-quote-conversion) dataset (`260,753` train rows, `173,836` test rows, `299` anonymized columns).

## Results Summary

| Iteration | Model / Approach | Features | 5-Fold OOF ROC-AUC | Public LB | Private LB |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline (80/20 split) | XGBoost (default) | 299 | 0.96533 | — | — |
| Feature Reduction | Hierarchical clustering (`average`, `\|Spearman\|`) | 30 | 0.90292 | — | — |
| Feature Reduction | Hierarchical clustering (`complete`, `\|Spearman\|`) | 30 | 0.88502 | — | — |
| Feature Reduction | Hierarchical clustering (`ward`) | 30 | 0.93653 | — | — |
| Feature Reduction | PCA (standardized) | 30 | 0.88821 | — | — |
| Feature Reduction | XGBoost Top-30 gain (dedup `\|r\| < 0.90`) | 30 | 0.95868 | — | — |
| **30-Col Submission** | **XGBoost Top-30 gain (Optuna-tuned)** | **30** | **0.96324** | **0.96415** | **0.96340** |
| Round 1 Ensemble | `XGB-d6` + `LGB-l63` + `CAT-d6` (blend) | 420+ | 0.96787 | — | — |
| **Final Ensemble** | **6-Model Blend (`CAT-d8`, `CAT-d6`, `LGB-l63`, `XGB-d6`)** | **447+** | **0.96804** | **0.96859** | **0.96825** |

## Final 6-Model Ensemble Weights (`prob_6model`)

- `cat_d8_rich` (`0.96787` OOF AUC): `0.522`
- `cat_d6` (`0.96769` OOF AUC): `0.260`
- `lgb_l63` (`0.96695` OOF AUC): `0.131`
- `xgb_d6` (`0.96703` OOF AUC): `0.087`
- `xgb_d8_rich` (`0.96676` OOF AUC): `0.000`
- `lgb_w127_rich` (`0.96679` OOF AUC): `0.000`

## Key Findings

1. **81 `A`/`B` column pairs (162 features)** have Spearman correlation `0.991–0.998`, yet keeping their differences improves AUC (`0.96232` vs `0.95868` when deduplicated).
2. **Feature reduction (`299 -> 30`)** via XGBoost gain keeps ~99.8% of the full baseline AUC (`0.96324`), outperforming PCA (`0.88821`) and clustering (`0.88502–0.93653`).
3. **Full engineered features + oblivious trees (CatBoost) + diverse GBDT blend** boosted CV from `0.96324` → **`0.96804`** and LB from `0.96415 / 0.96340` → **`0.96859 / 0.96825`**.
4. **Tight Public/Private gap (`0.00034`)** confirms strong generalization with no overfitting.

## Project Scripts

- `reduce_to_30.py` — Compares clustering, PCA, and XGBoost gain for `299 -> 30` reduction
- `build_dedup_30.py` — Compares raw Top-30, deduplicated Top-30, Ward, and Complete linkage; exports `train_30.csv` / `test_30.csv`
- `tune_xgb_30.py` — Optuna hyperparameter tuning + 5-fold CV on the 30-feature dataset
- `train_ensemble_969.py` — Round 1 full-feature engineering + 5-fold XGBoost / LightGBM / CatBoost ensemble
- `train_round2_fast.py` — Round 2 enriched features (`count==25/1`, group mean/std, extra interactions) + 6-model blend
- `train_cat_native_boost.py` / `train_round3_push969.py` — Experimental scripts (stopped early after reaching `0.96859 / 0.96825`)

## Reproduce

1. Download `train.csv.zip`, `test.csv.zip`, and `sample_submission.csv.zip` from the Kaggle competition into the repo root.
2. Run:
   ```bash
   python reduce_to_30.py
   python build_dedup_30.py
   python tune_xgb_30.py
   python train_ensemble_969.py
   python train_round2_fast.py
   ```
