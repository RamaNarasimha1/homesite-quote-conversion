# Homesite Quote Conversion

Predicting whether a customer purchases a quoted insurance policy (`QuoteConversion_Flag`) on the Kaggle [Homesite Quote Conversion](https://www.kaggle.com/competitions/homesite-quote-conversion) dataset (`260,753` training records, `173,836` test records, `299` anonymized columns, `18.75%` base conversion rate).

> **Submission & hardware note:** Leaderboard scores are from Kaggle **late submissions**. Training the GPU models (`XGBoost` `device="cuda"` and `CatBoost` `task_type="GPU"`) used an **NVIDIA RTX 3060 Laptop GPU**; CPU-only runs work by switching those flags, though they are slower.

---

## Key Results

### 1. Feature Reduction Experiments (Single 80/20 Stratified Split, Untuned XGBoost)

| Method | # Features | Val ROC-AUC | vs Full Baseline (`0.96533`) |
| :--- | :---: | :---: | :---: |
| Full baseline (cleaned + 5 date parts, **untuned**) | 299 | **0.96533** | — |
| XGBoost Top-30 gain (raw, **untuned**) | 30 | **0.96232** | `-0.00301` (`99.7%` of baseline) |
| XGBoost Top-30 gain (dedup `\|r\| < 0.90`, **untuned**) | 30 | 0.95868 | `-0.00665` |
| Hierarchical clustering (`ward`, **untuned**) | 30 | 0.93653 | `-0.02880` |
| Hierarchical clustering (`average`, `\|Spearman\|`) | 30 | 0.90292 | `-0.06241` |
| Hierarchical clustering (`complete`, `\|Spearman\|`) | 30 | 0.88502 | `-0.07031` |
| PCA (standardized, 30 components, 66.2% var) | 30 | 0.88821 | `-0.07712` |

### 2. Modeling & Submissions (5-Fold Stratified CV, Seed=42)

| Model / Blend | # Features | 5-Fold OOF AUC | Public LB | Private LB |
| :--- | :---: | :---: | :---: | :---: |
| 30-col XGBoost (Optuna-tuned) | 30 | 0.96324 | 0.96415 | 0.96340 |
| `xgb_d6` (Round 1, GPU) | 451 | 0.96703 | — | — |
| `lgb_l63` (Round 1, CPU) | 451 | 0.96695 | — | — |
| `cat_d6` (Round 1, GPU) | 451 | 0.96769 | — | — |
| `xgb_d8_rich` (Round 2, GPU — blend weight `0.000`) | 484 | 0.96676 | — | — |
| `lgb_w127_rich` (Round 2, CPU — blend weight `0.000`) | 484 | 0.96679 | — | — |
| **Single `cat_d8_rich` (Round 2, GPU)** | **484** | **0.96787** | — | — |
| **4-Model Active Blend (`prob_6model`)** | **451–484** | **0.96804** | **0.96859** | **0.96825** |

**Active blend weights** (6 candidates trained; 2 received weight `0.000`, so the deployed blend combines **4 models**):
- `cat_d8_rich`: `0.522`
- `cat_d6`: `0.260`
- `lgb_l63`: `0.131`
- `xgb_d6`: `0.087`
- `xgb_d8_rich`: `0.000`
- `lgb_w127_rich`: `0.000`

> **Production takeaway:** The 4-model blend only adds **`+0.00017` OOF AUC** over the single `cat_d8_rich` model (`0.96787` → `0.96804`). Most of the gain came from **using all features + feature engineering + CatBoost**. In production, **I would ship the single `CatBoost` model** for simpler serving and lower latency.

---

## Controlled 5-Fold Feature Ablation (`CatBoostClassifier`, `depth=6`, `lr=0.04`)

Every stage uses the exact same model config, GPU settings, and 5-fold `StratifiedKFold(seed=42)` (reproducible via `ablation_and_lift.py` + `features.py`):

| Stage | # Features | 5-Fold OOF AUC | Δ vs Previous |
| :--- | :---: | :---: | :---: |
| `raw` (cleaned base, constants dropped, `Field10` parsed) | 294 | 0.96642 | — |
| `+ dates & counts` (calendar features + row/group `-1`/`0`/`25`/`1`/mean/std) | 334 | **0.96735** | **`+0.00093`** |
| `+ A–B diffs` (all `A - B` pairs + near-duplicate differences) | 408 | 0.96728 | **`-0.00007`** |
| `+ freq & OOF TE` (frequency encoding + inner-5-fold target encoding) | 482 | **0.96767** | **`+0.00039`** |

**What the ablation actually shows:**
- Calendar features + row/group summary counts drove the **largest single gain (`+0.00093`)**.
- Frequency + leak-free out-of-fold target encoding added another **`+0.00039`** (`+0.00125` total over raw).
- Adding all explicit `A - B` differences **did not help** on CatBoost (`-0.00007`), likely because trees already capture differences directly and adding 74 collinear columns slightly diluted splits.

---

## Business Impact: Top-K% Quote Lift (Saved 5-Fold OOF Predictions)

Base conversion rate: **`18.75%`** (`48,894` buyers out of `260,753` quotes).

| Top Quotes Scored | # Quotes | Buyers Captured (CatBoost-d8) | Conversion Rate | Lift | Buyers Captured (4-Model Blend) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 10%** | 26,075 | **53.06%** | **99.50%** | **5.31×** | 53.06% |
| **Top 20%** | 52,151 | **82.24%** | **77.10%** | **4.11×** | 82.33% |
| **Top 30%** | 78,226 | **93.64%** | **58.53%** | **3.12×** | 93.71% |
| **Top 50%** | 130,376 | **99.45%** | **37.29%** | **1.99×** | 99.46% |

Prioritizing just the **top 20% of quotes** reaches **>82% of all buyers** at a **4.1× lift** over random targeting — and the single `CatBoost-d8` model matches the 4-model blend to within **0.09%** buyer capture.

---

## Repository Structure

- `features.py` — Shared data cleaning, cumulative ablation feature builder, and leak-free out-of-fold target encoding
- `reduce_to_30.py` — Single 80/20 split comparison of clustering, PCA, and XGBoost gain (`299 → 30`)
- `build_dedup_30.py` — Compares raw Top-30, deduplicated Top-30, Ward, and Complete linkage; exports `train_30.csv` / `test_30.csv`
- `tune_xgb_30.py` — Optuna hyperparameter tuning + 5-fold CV on the 30-feature dataset
- `train_ensemble_969.py` — Round 1 full-feature 5-fold XGBoost / LightGBM / CatBoost pipeline
- `train_round2_fast.py` — Round 2 enriched features + `cat_d8_rich`, `xgb_d8_rich`, `lgb_w127_rich` + optimal blend
- `ablation_and_lift.py` — Controlled 4-stage CatBoost ablation + business lift table generator
- `experiments/` — Archived exploratory scripts stopped early (`train_cat_native_boost.py`, `train_round3_push969.py`)
- `requirements.txt` — Pinned Python package versions
- `artifacts_30cols/` & `artifacts_ensemble/` — Saved JSON/CSV metrics and feature rankings (large raw zips, `.npy` arrays, and submission CSVs are gitignored)

## Reproduce

1. Install dependencies: `pip install -r requirements.txt`
2. Download `train.csv.zip`, `test.csv.zip`, and `sample_submission.csv.zip` from Kaggle into the repo root.
3. Run:
   ```bash
   python reduce_to_30.py
   python build_dedup_30.py
   python tune_xgb_30.py
   python train_ensemble_969.py
   python train_round2_fast.py
   python ablation_and_lift.py
   ```
