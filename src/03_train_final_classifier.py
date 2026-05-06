#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

CatBoost classification pipeline 

Purpose:
    Add CatBoost as another gradient-boosted tree classifier to compare against
    Logistic Regression, Random Forest, LightGBM, and XGBoost.

Why CatBoost here:
    - The dataset is structured tabular Census demographic / employment data.
    - It contains many categorical variables.
    - CatBoost can handle categorical features natively, so we do not need to
      one-hot encode the 32 categorical columns.
    - It supports sample_weight, so the Census sampling weight can be used in
      model fitting and weighted evaluation.

Default split:
    Train on year = 94 records and test on year = 95 records.
    Within the 1994 training split, the script creates a validation split for
    early stopping. The 1995 split remains a final holdout test set.

Important modeling choice:
    The Census `weight` column is NOT used as a feature. It is used as
    sample_weight. Class imbalance is handled with scale_pos_weight, computed
    from weighted class totals in the internal model-training split.

Outputs:
    outputs/classification_metrics_catboost.csv
    outputs/classification_metrics_plus_catboost.csv
    outputs/classification_metrics_all_models.csv
    outputs/classification_confusion_matrix_catboost_balanced.png
    outputs/classification_feature_importance_catboost_balanced.csv
    outputs/classification_predictions_catboost_balanced.csv
    outputs/classification_catboost_model.cbm
    outputs/classification_catboost_run_config.json

Run:
    python src/03_train_final_classifier.py

"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import catboost
    from catboost import CatBoostClassifier, Pool
except ImportError:  # handled in main() with a clean message
    catboost = None
    CatBoostClassifier = None
    Pool = None


# These fields are genuinely numeric / continuous-ish for this dataset.
# Numeric-looking recode columns are intentionally treated as categorical.
NUMERIC_FEATURES = [
    "age",
    "wage per hour",
    "capital gains",
    "capital losses",
    "dividends from stocks",
    "num persons worked for employer",
    "weeks worked in year",
]

TARGET_COL = "label"
WEIGHT_COL = "weight"
YEAR_COL = "year"
POSITIVE_CLASS_NAME = ">50K"
NEGATIVE_CLASS_NAME = "<=50K"
MODEL_NAME = "catboost_balanced"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a CatBoost income classifier for the census take-home project."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to census-bureau.data. Default: auto-detect in current folder or common data folders.",
    )
    parser.add_argument(
        "--columns",
        type=Path,
        default=None,
        help="Path to census-bureau.columns. Default: auto-detect in current folder or common data folders.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("outputs"),
        help="Directory where output artifacts will be saved. Default: outputs/",
    )
    parser.add_argument(
        "--split",
        choices=["year", "random"],
        default="year",
        help="Train/test split strategy. Default: year, i.e. train on 1994 and test on 1995.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test size used only when --split random. Default: 0.2",
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.2,
        help=(
            "Fraction of the training split reserved for early-stopping validation. "
            "For the default year split, this is taken from 1994 only; 1995 remains final test. "
            "Default: 0.2"
        ),
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed. Default: 42",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Optional random sample size for faster debugging. Default: use full dataset.",
    )
    parser.add_argument(
        "--include-year-feature",
        action="store_true",
        help="Include year as a model feature. Default: exclude year when it is used for splitting.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=2500,
        help="Maximum boosting iterations. Early stopping usually stops earlier. Default: 2500",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.03,
        help="CatBoost learning rate. Default: 0.03",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=6,
        help="Tree depth. Default: 6",
    )
    parser.add_argument(
        "--l2-leaf-reg",
        type=float,
        default=6.0,
        help="L2 leaf regularization. Default: 6.0",
    )
    parser.add_argument(
        "--random-strength",
        type=float,
        default=1.0,
        help="Randomness strength for score calculation. Default: 1.0",
    )
    parser.add_argument(
        "--bagging-temperature",
        type=float,
        default=1.0,
        help="Bayesian bootstrap bagging temperature. Default: 1.0",
    )
    parser.add_argument(
        "--border-count",
        type=int,
        default=254,
        help="Number of splits for numerical features. Default: 254",
    )
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=120,
        help="Early stopping rounds using the validation set. Default: 120",
    )
    parser.add_argument(
        "--no-class-balance",
        action="store_true",
        help="Disable scale_pos_weight. Census sample_weight will still be used.",
    )
    parser.add_argument(
        "--task-type",
        choices=["CPU", "GPU"],
        default="CPU",
        help="CatBoost task type. Default: CPU. Try GPU only if your CatBoost installation supports it.",
    )
    parser.add_argument(
        "--thread-count",
        type=int,
        default=-1,
        help="Number of CPU threads for CatBoost. Default: -1, use all available threads.",
    )
    parser.add_argument(
        "--verbose-eval",
        type=int,
        default=250,
        help="Print training progress every N iterations. Default: 250",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain CatBoost even if final CatBoost artifacts already exist.",
    )
    return parser.parse_args()


def auto_find_file(filename: str) -> Path:
    candidates = [
        Path(filename),
        Path("data") / filename,
        Path("data/raw") / filename,
        Path("raw") / filename,
        Path("input") / filename,
        Path("inputs") / filename,
        Path("../") / filename,
        Path("../data") / filename,
        Path("../data/raw") / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find {filename}. Pass the path explicitly, e.g. --data path/to/{filename}"
    )


def read_column_names(columns_path: Path) -> List[str]:
    columns = [line.strip() for line in columns_path.read_text(encoding="utf-8").splitlines()]
    columns = [c for c in columns if c]
    if not columns:
        raise ValueError(f"No columns found in {columns_path}")
    return columns


def normalize_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace in string-like columns and normalize '?' / '' to missing."""
    for col in df.columns:
        if is_object_dtype(df[col]) or is_string_dtype(df[col]):
            df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
            df[col] = df[col].replace({"?": np.nan, "": np.nan})
    return df


def parse_income_label(value: object) -> int:
    text = str(value).strip()
    text = text.replace(".", "")
    text = re.sub(r"\s+", " ", text)

    if text.startswith("50000+") or text in {">50K", "> 50K", ">=50K"}:
        return 1
    if text.startswith("- 50000") or text.startswith("-50000") or text in {
        "<=50K",
        "<= 50K",
        "<50K",
        "< 50K",
    }:
        return 0

    raise ValueError(f"Unrecognized label value: {value!r}")


def load_dataset(data_path: Path, columns_path: Path, sample_rows: Optional[int], random_state: int) -> pd.DataFrame:
    columns = read_column_names(columns_path)
    df = pd.read_csv(
        data_path,
        header=None,
        names=columns,
        sep=",",
        engine="python",
        na_values=["?"],
        keep_default_na=False,
    )
    df = normalize_string_columns(df)

    required = {TARGET_COL, WEIGHT_COL, YEAR_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df[TARGET_COL] = df[TARGET_COL].map(parse_income_label).astype(int)
    df[WEIGHT_COL] = pd.to_numeric(df[WEIGHT_COL], errors="coerce")
    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce").astype("Int64")

    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=[TARGET_COL, WEIGHT_COL, YEAR_COL]).copy()
    after = len(df)
    if after < before:
        print(f"Dropped {before - after:,} rows with missing target/weight/year.")

    if sample_rows is not None and sample_rows < len(df):
        df = df.sample(n=sample_rows, random_state=random_state).copy()
        print(f"Using sampled dataset for debugging: {len(df):,} rows")

    return df


def split_dataset(df: pd.DataFrame, split: str, test_size: float, random_state: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if split == "year":
        train_df = df[df[YEAR_COL] == 94].copy()
        test_df = df[df[YEAR_COL] == 95].copy()
        if train_df.empty or test_df.empty:
            raise ValueError("Year split failed. Expected both year=94 and year=95 records. Try --split random.")
        return train_df, test_df

    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COL],
    )
    return train_df.copy(), test_df.copy()


def split_training_validation(
    train_df: pd.DataFrame,
    validation_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create an internal validation split from the training data for early stopping."""
    if not (0.0 < validation_size < 0.5):
        raise ValueError("--validation-size must be between 0.0 and 0.5, e.g. 0.2")

    from sklearn.model_selection import train_test_split

    model_train_df, valid_df = train_test_split(
        train_df,
        test_size=validation_size,
        random_state=random_state,
        stratify=train_df[TARGET_COL],
    )
    return model_train_df.copy(), valid_df.copy()


def make_feature_lists(df: pd.DataFrame, include_year_feature: bool) -> Tuple[List[str], List[str], List[str]]:
    exclude = {TARGET_COL, WEIGHT_COL}
    if not include_year_feature:
        exclude.add(YEAR_COL)

    features = [c for c in df.columns if c not in exclude]
    numeric_features = [c for c in NUMERIC_FEATURES if c in features]
    categorical_features = [c for c in features if c not in numeric_features]
    return features, numeric_features, categorical_features


def prepare_catboost_frame(
    frame: pd.DataFrame,
    features: List[str],
    numeric_features: List[str],
    categorical_features: List[str],
) -> pd.DataFrame:
    """Prepare a DataFrame for CatBoost native categorical handling."""
    X = frame[features].copy()

    for col in numeric_features:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # CatBoost categorical features must be strings/integers; convert missing values to a stable token.
    for col in categorical_features:
        X[col] = X[col].astype("string").fillna("Unknown").astype(str)

    return X


def compute_weighted_scale_pos_weight(y: pd.Series, sample_weight: pd.Series) -> float:
    y_np = y.to_numpy()
    w_np = sample_weight.to_numpy(dtype=float)
    pos_weight = float(np.sum(w_np[y_np == 1]))
    neg_weight = float(np.sum(w_np[y_np == 0]))
    if pos_weight <= 0:
        raise ValueError("Cannot compute scale_pos_weight because the training split has no positive class rows.")
    return neg_weight / pos_weight


def get_best_iteration(model: CatBoostClassifier) -> object:
    try:
        value = model.get_best_iteration()
        if value is not None:
            return value
    except Exception:
        pass
    return np.nan


def get_best_score_summary(model: CatBoostClassifier) -> Dict[str, object]:
    summary: Dict[str, object] = {}
    try:
        best_score = model.get_best_score()
        validation_scores = best_score.get("validation", {}) if isinstance(best_score, dict) else {}
        for key, value in validation_scores.items():
            safe_key = re.sub(r"[^A-Za-z0-9_]+", "_", key).strip("_").lower()
            if safe_key:
                summary[f"validation_best_{safe_key}"] = value
    except Exception:
        pass

    try:
        evals = model.get_evals_result()
        validation = evals.get("validation", {}) if isinstance(evals, dict) else {}
        for metric_name, values in validation.items():
            safe_key = re.sub(r"[^A-Za-z0-9_]+", "_", metric_name).strip("_").lower()
            if not safe_key or not values:
                continue
            arr = np.asarray(values, dtype=float)
            if "auc" in safe_key or "prauc" in safe_key:
                best_idx = int(np.argmax(arr))
                best_val = float(arr[best_idx])
            else:
                best_idx = int(np.argmin(arr))
                best_val = float(arr[best_idx])
            summary[f"validation_best_{safe_key}_iteration"] = best_idx
            summary[f"validation_best_{safe_key}_from_history"] = best_val
            summary[f"validation_final_{safe_key}"] = float(arr[-1])
            summary["validation_rounds_run"] = int(len(arr))
    except Exception:
        pass

    return summary


def predict_positive_scores(model: CatBoostClassifier, X_test: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X_test)[:, 1]


def evaluate_binary_classifier(
    model: CatBoostClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sample_weight_test: pd.Series,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    y_score = predict_positive_scores(model, X_test)
    y_pred = (y_score >= 0.5).astype(int)

    metrics = {
        "model": MODEL_NAME,
        "accuracy_weighted": accuracy_score(y_test, y_pred, sample_weight=sample_weight_test),
        "precision_>50K_weighted": precision_score(
            y_test, y_pred, sample_weight=sample_weight_test, zero_division=0
        ),
        "recall_>50K_weighted": recall_score(
            y_test, y_pred, sample_weight=sample_weight_test, zero_division=0
        ),
        "f1_>50K_weighted": f1_score(
            y_test, y_pred, sample_weight=sample_weight_test, zero_division=0
        ),
    }

    try:
        metrics["roc_auc_weighted"] = roc_auc_score(y_test, y_score, sample_weight=sample_weight_test)
    except ValueError:
        metrics["roc_auc_weighted"] = np.nan

    try:
        metrics["average_precision_weighted"] = average_precision_score(
            y_test, y_score, sample_weight=sample_weight_test
        )
    except ValueError:
        metrics["average_precision_weighted"] = np.nan

    best_iter = get_best_iteration(model)
    metrics["best_iteration"] = int(best_iter) if pd.notna(best_iter) else np.nan
    return metrics, y_pred, y_score


def save_confusion_matrix_plot(cm: np.ndarray, model_name: str, outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm)
    ax.set_title(f"Confusion Matrix: {model_name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([NEGATIVE_CLASS_NAME, POSITIVE_CLASS_NAME])
    ax.set_yticklabels([NEGATIVE_CLASS_NAME, POSITIVE_CLASS_NAME])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,.0f}", ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def save_feature_importance(model: CatBoostClassifier, feature_names: List[str], outpath: Path) -> None:
    try:
        importances = model.get_feature_importance(type="PredictionValuesChange")
    except Exception:
        importances = model.feature_importances_

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_prediction_values_change": importances,
        }
    )
    total = float(np.sum(np.abs(importance["importance_prediction_values_change"])))
    if total > 0:
        importance["importance_pct"] = importance["importance_prediction_values_change"] / total
    else:
        importance["importance_pct"] = np.nan

    importance = importance.sort_values("importance_prediction_values_change", ascending=False)
    importance.to_csv(outpath, index=False)


def print_dataset_summary(df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    def weighted_rate(part: pd.DataFrame) -> float:
        return float(np.average(part[TARGET_COL], weights=part[WEIGHT_COL]))

    print("\n=== Dataset summary ===")
    print(f"Total rows: {len(df):,}")
    print(f"Train rows: {len(train_df):,}")
    print(f"Test rows:  {len(test_df):,}")
    print("\nUnweighted label distribution:")
    print(df[TARGET_COL].value_counts().rename(index={0: NEGATIVE_CLASS_NAME, 1: POSITIVE_CLASS_NAME}))
    print("\nWeighted >50K rate:")
    print(f"All:   {weighted_rate(df):.4%}")
    print(f"Train: {weighted_rate(train_df):.4%}")
    print(f"Test:  {weighted_rate(test_df):.4%}")


def merge_with_existing_metrics(outdir: Path, cat_metrics_df: pd.DataFrame) -> Tuple[Optional[Path], Path]:
    candidate_paths = [
        outdir / "classification_metrics.csv",
        outdir / "classification_metrics_lightgbm.csv",
        outdir / "classification_metrics_xgboost.csv",
        outdir / "classification_metrics_catboost.csv",
    ]

    frames = []
    for path in candidate_paths:
        if path.exists():
            try:
                frames.append(pd.read_csv(path))
            except Exception as exc:
                print(f"Warning: could not read existing metrics file {path}: {exc}")

    frames.append(cat_metrics_df)
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["model"], keep="last")
    if "average_precision_weighted" in combined.columns:
        combined = combined.sort_values("average_precision_weighted", ascending=False)
    elif "f1_>50K_weighted" in combined.columns:
        combined = combined.sort_values("f1_>50K_weighted", ascending=False)

    plus_path = None
    if any(path.exists() for path in candidate_paths):
        plus_path = outdir / "classification_metrics_plus_catboost.csv"
        combined.to_csv(plus_path, index=False)

    all_path = outdir / "classification_metrics_all_models.csv"
    combined.to_csv(all_path, index=False)
    return plus_path, all_path


def save_run_config(args: argparse.Namespace, outdir: Path, metadata: Dict[str, object]) -> None:
    config = vars(args).copy()
    config.update(metadata)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    (outdir / "classification_catboost_run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )


def main() -> None:
    if CatBoostClassifier is None or Pool is None or catboost is None:
        print("CatBoost is not installed in this Python environment.", file=sys.stderr)
        print("Install it with:", file=sys.stderr)
        print("  python -m pip install catboost", file=sys.stderr)
        sys.exit(1)

    args = parse_args()
    data_path = args.data if args.data is not None else auto_find_file("census-bureau.data")
    columns_path = args.columns if args.columns is not None else auto_find_file("census-bureau.columns")
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    reusable_artifacts = [
        outdir / "classification_predictions_catboost_balanced.csv",
        outdir / "classification_metrics_catboost.csv",
        outdir / "classification_feature_importance_catboost_balanced.csv",
        outdir / "classification_catboost_model.cbm",
    ]
    if not args.force and all(path.exists() for path in reusable_artifacts):
        print("Existing final CatBoost artifacts found; skipping retraining.")
        print("Use --force to retrain the final classifier.")
        for path in reusable_artifacts:
            print(f"  {path}")
        return

    print(f"Reading data from:    {data_path}")
    print(f"Reading columns from: {columns_path}")
    print(f"CatBoost version:     {catboost.__version__}")

    df = load_dataset(data_path, columns_path, args.sample_rows, args.random_state)
    train_df, test_df = split_dataset(df, args.split, args.test_size, args.random_state)
    print_dataset_summary(df, train_df, test_df)

    if args.split == "year" and args.include_year_feature:
        print(
            "\nWarning: You are using year as both split key and feature. "
            "This is usually not recommended for the year-based baseline."
        )

    features, numeric_features, categorical_features = make_feature_lists(df, args.include_year_feature)
    print("\n=== Feature setup ===")
    print(f"Total features: {len(features)}")
    print(f"Numeric features: {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")
    print(f"Excluded from X: {TARGET_COL}, {WEIGHT_COL}" + ("" if args.include_year_feature else f", {YEAR_COL}"))

    model_train_df, valid_df = split_training_validation(train_df, args.validation_size, args.random_state)
    print("\n=== Internal validation split for early stopping ===")
    print(f"Model-train rows: {len(model_train_df):,}")
    print(f"Validation rows:  {len(valid_df):,}")
    print("Final test rows remain held out from year 95." if args.split == "year" else "Final test rows remain held out from the random split.")

    X_model_train = prepare_catboost_frame(model_train_df, features, numeric_features, categorical_features)
    X_valid = prepare_catboost_frame(valid_df, features, numeric_features, categorical_features)
    X_test = prepare_catboost_frame(test_df, features, numeric_features, categorical_features)

    y_model_train = model_train_df[TARGET_COL]
    y_valid = valid_df[TARGET_COL]
    y_test = test_df[TARGET_COL]
    w_model_train = model_train_df[WEIGHT_COL]
    w_valid = valid_df[WEIGHT_COL]
    w_test = test_df[WEIGHT_COL]

    cat_feature_indices = [features.index(col) for col in categorical_features]
    scale_pos_weight = (
        1.0 if args.no_class_balance else compute_weighted_scale_pos_weight(y_model_train, w_model_train)
    )

    print("\n=== Training CatBoost ===")
    print(f"Model: {MODEL_NAME}")
    print("Use Census sample_weight: True")
    print(f"scale_pos_weight: {scale_pos_weight:.4f}" + (" (disabled)" if args.no_class_balance else ""))
    print(f"Native categorical features: {len(categorical_features)}")
    print("Early stopping monitor: validation PRAUC")
    print(f"task_type: {args.task_type}")

    train_pool = Pool(
        data=X_model_train,
        label=y_model_train,
        cat_features=cat_feature_indices,
        weight=w_model_train,
        feature_names=features,
    )
    valid_pool = Pool(
        data=X_valid,
        label=y_valid,
        cat_features=cat_feature_indices,
        weight=w_valid,
        feature_names=features,
    )

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="PRAUC",
        custom_metric=["AUC", "F1", "Precision", "Recall"],
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        l2_leaf_reg=args.l2_leaf_reg,
        random_strength=args.random_strength,
        bagging_temperature=args.bagging_temperature,
        border_count=args.border_count,
        scale_pos_weight=scale_pos_weight,
        random_seed=args.random_state,
        od_type="Iter",
        od_wait=args.early_stopping_rounds if args.early_stopping_rounds > 0 else None,
        use_best_model=True,
        task_type=args.task_type,
        thread_count=args.thread_count,
        allow_writing_files=False,
        verbose=args.verbose_eval,
    )

    model.fit(train_pool, eval_set=valid_pool)

    metrics, y_pred, y_score = evaluate_binary_classifier(model, X_test, y_test, w_test)
    metrics.update(get_best_score_summary(model))
    metrics_df = pd.DataFrame([metrics])

    print("\nWeighted metrics at default threshold 0.50:")
    for k, v in metrics.items():
        if k == "model":
            continue
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\nUnweighted classification report at default threshold 0.50:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[NEGATIVE_CLASS_NAME, POSITIVE_CLASS_NAME],
            zero_division=0,
        )
    )

    cm_weighted = confusion_matrix(y_test, y_pred, sample_weight=w_test, labels=[0, 1])
    cm_path = outdir / f"classification_confusion_matrix_{MODEL_NAME}.png"
    save_confusion_matrix_plot(cm_weighted, MODEL_NAME, cm_path)
    print(f"Saved confusion matrix: {cm_path}")

    pred_path = outdir / f"classification_predictions_{MODEL_NAME}.csv"
    pd.DataFrame(
        {
            "y_true": y_test.to_numpy(),
            "y_pred": y_pred,
            "score_or_probability_>50K": y_score,
            "sample_weight": w_test.to_numpy(),
        }
    ).to_csv(pred_path, index=False)
    print(f"Saved predictions: {pred_path}")

    importance_path = outdir / f"classification_feature_importance_{MODEL_NAME}.csv"
    save_feature_importance(model, features, importance_path)
    print(f"Saved feature importance: {importance_path}")

    model_path = outdir / "classification_catboost_model.cbm"
    model.save_model(model_path)
    print(f"Saved CatBoost model: {model_path}")

    metrics_path = outdir / "classification_metrics_catboost.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved CatBoost metrics: {metrics_path}")

    plus_path, all_path = merge_with_existing_metrics(outdir, metrics_df)
    if plus_path is not None:
        print(f"Saved combined metrics: {plus_path}")
    print(f"Saved all-model metrics: {all_path}")

    print("\n=== Combined model comparison ===")
    combined_display = pd.read_csv(all_path)

    display_cols = [
        "model",
        "accuracy_weighted",
        "precision_>50K_weighted",
        "recall_>50K_weighted",
        "f1_>50K_weighted",
        "roc_auc_weighted",
        "average_precision_weighted",
        "best_iteration",
        "early_stopping_metric",
        "validation_best_aucpr",
        "validation_best_prauc",
    ]

    display_cols = [c for c in display_cols if c in combined_display.columns]
    print(combined_display[display_cols].to_string(index=False))

    save_run_config(
        args,
        outdir,
        metadata={
            "model_name": MODEL_NAME,
            "data_path": data_path,
            "columns_path": columns_path,
            "n_rows_total": len(df),
            "n_rows_train_full": len(train_df),
            "n_rows_model_train": len(model_train_df),
            "n_rows_validation": len(valid_df),
            "n_rows_test": len(test_df),
            "features": features,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "categorical_feature_indices": cat_feature_indices,
            "scale_pos_weight": scale_pos_weight,
            "catboost_version": catboost.__version__,
        },
    )
    print(f"Saved run config: {outdir / 'classification_catboost_run_config.json'}")

    print("\nNext command for business threshold analysis:")
    print(
        "python 05_tune_classification_threshold.py "
        "--predictions outputs/classification_predictions_catboost_balanced.csv "
        "--model-name catboost_balanced"
    )


if __name__ == "__main__":
    main()
