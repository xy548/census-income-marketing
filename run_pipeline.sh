#!/usr/bin/env bash
set -euo pipefail

python src/01_prepare_eda.py
python src/02_compare_classifiers.py
python src/03_train_final_classifier.py
python src/04_analyze_thresholds.py
python src/05_review_feature_importance.py
python src/06_train_segmentation.py
python src/07_build_marketing_strategy.py
