# Census Income Marketing Modeling Project

## Objective

This project addresses a retail marketing take-home problem using weighted 1994–1995 Census Bureau data. The client wants to:

1. Predict whether an individual belongs to the `>50K` income group.
2. Create interpretable customer segments for marketing strategy.

The project treats this as both a machine-learning and business-targeting problem: the model is not only evaluated as a binary classifier, but also converted into practical score thresholds, top-percent targeting rules, and segment-level marketing recommendations.

---

## Final approach

### Classification

The project formally compares the following classifiers:

1. Dummy majority-class baseline
2. Logistic Regression
3. Random Forest
4. LightGBM
5. XGBoost
6. CatBoost

CatBoost is selected as the final classifier because it achieved the strongest overall holdout performance and handles the dataset's many categorical demographic and employment variables natively.

Key final CatBoost results from the 1995 holdout set:

| Metric | Value |
|---|---:|
| Weighted ROC-AUC | 0.949 |
| Weighted average precision | 0.665 |
| Default threshold precision for `>50K` | 70.36% |
| Default threshold recall for `>50K` | 50.33% |
| Default threshold F1 for `>50K` | 58.68% |

The final targeting recommendation uses CatBoost scores rather than accuracy alone:

| Strategy | Target share | Precision | Recall | F1 | Lift |
|---|---:|---:|---:|---:|---:|
| Balanced threshold = 0.35 | 6.99% | 60.28% | 62.46% | 61.35% | 8.94x |
| Conservative threshold = 0.50 | 4.82% | 70.36% | 50.33% | 58.68% | 10.44x |
| Top 10% targeting | 10.00% | 49.57% | 73.53% | 59.22% | 7.35x |

### Segmentation

The final segmentation model is K-Prototypes with `k=5`, selected because the dataset contains mixed numeric and categorical variables. The income label is excluded from clustering and used only afterward to profile each segment.

| Segment | Business name | Population share | `>50K` rate | Lift |
|---:|---|---:|---:|---:|
| 1 | Affluent Professional / Managerial Niche | 1.97% | 30.66% | 4.79x |
| 2 | Mainstream Full-Time Working Adults | 42.73% | 12.09% | 1.89x |
| 3 | Hourly / Unionized Blue-Collar & Clerical Workers | 4.46% | 5.75% | 0.90x |
| 4 | Older Retired / Out-of-Labor-Force Households | 20.89% | 1.79% | 0.28x |
| 5 | Children / Dependents / Non-Working Youth | 29.95% | 0.016% | 0.003x |

The final business activation layer combines CatBoost score bands with K-Prototypes segments.

---

## Project structure

```text
census-income-marketing/
├── README.md
├── requirements.txt
├── run_pipeline.sh
├── .gitignore
├── data/
│   ├── census-bureau.data
│   └── census-bureau.columns
├── src/
│   ├── 01_prepare_eda.py
│   ├── 02_compare_classifiers.py
│   ├── 03_train_final_classifier.py
│   ├── 04_analyze_thresholds.py
│   ├── 05_review_feature_importance.py
│   ├── 06_train_segmentation.py
│   ├── 07_build_marketing_strategy.py
│   └── model_candidates/
│       ├── train_baselines.py
│       ├── train_lightgbm_classifier.py
│       └── train_xgboost_classifier.py
└── tableau/
    └── screenshots/
        ├── 01_weighted_income_by_age.png
        ├── 02_weighted_income_by_education.png
        ├── 03_weighted_income_by_weeks_worked.png
        └── 04_weighted_income_by_occupation.png

```

---

## Setup

Place the raw data files in `data/`:

```text
data/census-bureau.data
data/census-bureau.columns
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the full pipeline:

```bash
bash run_pipeline.sh
```

---

## Pipeline steps

### 1. Prepare EDA / Tableau data

```bash
python src/01_prepare_eda.py
```

Outputs:

```text
outputs/eda/eda_tableau_ready.csv
outputs/eda/eda_target_summary.csv
outputs/eda/eda_missing_summary.csv
outputs/eda/eda_added_fields_dictionary.csv
```

### 2. Compare classifiers

```bash
python src/02_compare_classifiers.py
```

This trains Logistic Regression, Random Forest, LightGBM, XGBoost, and CatBoost, then creates the formal model-selection evidence. XGBoost and CatBoost use an internal validation split from the 1994 training records for early stopping; the 1995 records remain the final holdout test set.

Outputs include:

```text
outputs/classification_model_comparison.csv
outputs/classification_model_comparison.png
outputs/classification_model_selection_summary.txt
```

### 3. Train final classifier

```bash
python src/03_train_final_classifier.py
```

The final classifier is CatBoost. If CatBoost artifacts already exist from step 2, this script reuses them by default. Use `--force` to retrain.

Outputs include:

```text
outputs/classification_predictions_catboost_balanced.csv
outputs/classification_metrics_catboost.csv
outputs/classification_feature_importance_catboost_balanced.csv
outputs/classification_catboost_model.cbm
```

### 4. Analyze thresholds and lift

```bash
python src/04_analyze_thresholds.py
```

Outputs include:

```text
outputs/classification_threshold_metrics.csv
outputs/classification_top_percent_metrics.csv
outputs/classification_decile_lift.csv
outputs/classification_threshold_recommendations.txt
```

### 5. Review feature importance

```bash
python src/05_review_feature_importance.py
```

Outputs include:

```text
outputs/feature_importance_review.csv
outputs/feature_importance_top_catboost.csv
outputs/feature_importance_top_catboost.png
outputs/feature_importance_group_summary.csv
outputs/feature_importance_review.txt
```

Feature importance is interpreted as predictive importance, not causality.

### 6. Train segmentation model

```bash
python src/06_train_segmentation.py --k 5
```

Outputs include:

```text
outputs/kprototypes_segment_summary.csv
outputs/kprototypes_numeric_profile.csv
outputs/kprototypes_top_categorical_drivers.csv
outputs/kprototypes_segment_assignments.csv
outputs/kprototypes_business_summary.txt
```

### 7. Build score-based marketing strategy

```bash
python src/07_build_marketing_strategy.py
```

Outputs include:

```text
outputs/marketing_score_band_summary.csv
outputs/marketing_segment_score_matrix.csv
outputs/marketing_segment_priority_recommendations.csv
outputs/marketing_business_recommendations.txt
```

---

## Tableau EDA

The Tableau dashboard should use:

```text
outputs/eda/eda_tableau_ready.csv
```

Core Tableau calculations:

```text
Weighted population size = SUM([population_weight])
Weighted >50K count      = SUM([weighted_income_flag])
Weighted >50K rate       = SUM([weighted_income_flag]) / SUM([population_weight])
Unweighted >50K rate     = AVG([income_gt_50k])
```

Recommended screenshots to export into `tableau/screenshots/`:

```text
01_weighted_income_by_age.png
02_weighted_income_by_education.png
03_weighted_income_by_weeks_worked.png
04_weighted_income_by_occupation.png
05_weighted_income_by_segment.png
```

Screenshots are preferred for GitHub review because reviewers may not have Tableau installed.

---

## Modeling choices

- The Census `weight` column is not used as a normal model feature.
- `weight` is used as `sample_weight` during model fitting and weighted evaluation.
- The default train/test split is time-based: train on 1994 and test on 1995.
- The income label is excluded from segmentation and only used after clustering to profile segments.
- Accuracy is not the main classification metric because the `>50K` class is rare; precision, recall, F1, ROC-AUC, average precision, and lift are emphasized.

---
