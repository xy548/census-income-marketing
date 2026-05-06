#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LightGBM classification pipeline 

Purpose:
    Add a stronger gradient-boosted tree model to compare against the earlier
    Logistic Regression and Random Forest baselines.

Why LightGBM here:
    - The dataset is tabular.
    - It has many categorical demographic / employment features.
    - LightGBM can consume pandas categorical columns directly, avoiding a very
      wide one-hot representation for the final model.
    - It supports sample_weight, so the Census sampling weight can be used during
      training and evaluation.

Default split:
    Train on year = 94 records and test on year = 95 records.

Important modeling choice:
    The Census `weight` column is NOT used as a feature. It is used as
    sample_weight. Class imbalance is handled with scale_pos_weight, computed
    from weighted class totals in the training set.

Outputs:
    outputs/classification_metrics_lightgbm.csv
    outputs/classification_metrics_plus_lightgbm.csv     # if old metrics exist
    outputs/classification_confusion_matrix_lightgbm_balanced.png
    outputs/classification_feature_importance_lightgbm_balanced.csv
    outputs/classification_predictions_lightgbm_balanced.csv
    outputs/classification_lightgbm_run_config.json

Run:
    python train_lightgbm_classifier.py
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
    import lightgbm as lgb
    from lightgbm import LGBMClassifier
except ImportError:  # handled in main() with a clean message
    lgb = None
    LGBMClassifier = None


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
MODEL_NAME = "lightgbm_balanced"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a LightGBM income classifier for the census take-home project."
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
        "--n-estimators",
        type=int,
        default=1200,
        help="Maximum number of boosting rounds. Early stopping usually stops earlier. Default: 1200",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.03,
        help="LightGBM learning rate. Default: 0.03",
    )
    parser.add_argument(
        "--num-leaves",
        type=int,
        default=63,
        help="Maximum leaves per tree. Default: 63",
    )
    parser.add_argument(
        "--min-child-samples",
        type=int,
        default=120,
        help="Minimum data rows in one leaf. Larger values reduce overfitting. Default: 120",
    )
    parser.add_argument(
        "--subsample",
        type=float,
        default=0.85,
        help="Row subsampling fraction per boosting iteration. Default: 0.85",
    )
    parser.add_argument(
        "--colsample-bytree",
        type=float,
        default=0.85,
        help="Feature subsampling fraction per tree. Default: 0.85",
    )
    parser.add_argument(
        "--reg-alpha",
        type=float,
        default=0.1,
        help="L1 regularization. Default: 0.1",
    )
    parser.add_argument(
        "--reg-lambda",
        type=float,
        default=1.0,
        help="L2 regularization. Default: 1.0",
    )
    parser.add_argument(
        "--early-stopping-rounds",
        type=int,
        default=80,
        help="Early stopping rounds using the validation set. Default: 80",
    )
    parser.add_argument(
        "--no-class-balance",
        action="store_true",
        help="Disable scale_pos_weight. Census sample_weight will still be used.",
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


def make_feature_lists(df: pd.DataFrame, include_year_feature: bool) -> Tuple[List[str], List[str], List[str]]:
    exclude = {TARGET_COL, WEIGHT_COL}
    if not include_year_feature:
        exclude.add(YEAR_COL)

    features = [c for c in df.columns if c not in exclude]
    numeric_features = [c for c in NUMERIC_FEATURES if c in features]
    categorical_features = [c for c in features if c not in numeric_features]
    return features, numeric_features, categorical_features


def align_categorical_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    categorical_features: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Convert categorical columns to shared pandas category dtype for LightGBM."""
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in categorical_features:
        train_values = train_df[col].astype("string").fillna("Unknown")
        test_values = test_df[col].astype("string").fillna("Unknown")
        categories = pd.Index(pd.concat([train_values, test_values], ignore_index=True).unique())
        if "Unknown" not in categories:
            categories = categories.insert(0, "Unknown")
        dtype = pd.CategoricalDtype(categories=categories, ordered=False)
        train_df[col] = train_values.astype(dtype)
        test_df[col] = test_values.astype(dtype)

    return train_df, test_df


def prepare_lightgbm_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: List[str],
    numeric_features: List[str],
    categorical_features: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X_train = train_df[features].copy()
    X_test = test_df[features].copy()

    for col in numeric_features:
        X_train[col] = pd.to_numeric(X_train[col], errors="coerce")
        X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

    X_train, X_test = align_categorical_columns(X_train, X_test, categorical_features)
    return X_train, X_test


def compute_weighted_scale_pos_weight(y: pd.Series, sample_weight: pd.Series) -> float:
    y_np = y.to_numpy()
    w_np = sample_weight.to_numpy(dtype=float)
    pos_weight = float(np.sum(w_np[y_np == 1]))
    neg_weight = float(np.sum(w_np[y_np == 0]))
    if pos_weight <= 0:
        raise ValueError("Cannot compute scale_pos_weight because the training split has no positive class rows.")
    return neg_weight / pos_weight


def evaluate_binary_classifier(
    model: LGBMClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sample_weight_test: pd.Series,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    y_score = model.predict_proba(X_test)[:, 1]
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

    best_iter = getattr(model, "best_iteration_", None)
    metrics["best_iteration"] = int(best_iter) if best_iter is not None else np.nan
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


def save_feature_importance(model: LGBMClassifier, outpath: Path) -> None:
    booster = model.booster_
    feature_names = booster.feature_name()
    split_importance = booster.feature_importance(importance_type="split")
    gain_importance = booster.feature_importance(importance_type="gain")

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_split": split_importance,
            "importance_gain": gain_importance,
        }
    )
    total_gain = float(importance["importance_gain"].sum())
    if total_gain > 0:
        importance["importance_gain_pct"] = importance["importance_gain"] / total_gain
    else:
        importance["importance_gain_pct"] = np.nan

    importance = importance.sort_values(["importance_gain", "importance_split"], ascending=False)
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


def merge_with_existing_metrics(outdir: Path, lightgbm_metrics_df: pd.DataFrame) -> Optional[Path]:
    existing_path = outdir / "classification_metrics.csv"
    if not existing_path.exists():
        return None

    existing = pd.read_csv(existing_path)
    combined = pd.concat([existing, lightgbm_metrics_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["model"], keep="last")
    if "f1_>50K_weighted" in combined.columns:
        combined = combined.sort_values("f1_>50K_weighted", ascending=False)

    combined_path = outdir / "classification_metrics_plus_lightgbm.csv"
    combined.to_csv(combined_path, index=False)
    return combined_path


def save_run_config(args: argparse.Namespace, outdir: Path, metadata: Dict[str, object]) -> None:
    config = vars(args).copy()
    config.update(metadata)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    (outdir / "classification_lightgbm_run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )


def main() -> None:
    if LGBMClassifier is None or lgb is None:
        print("LightGBM is not installed in this Python environment.", file=sys.stderr)
        print("Install it with:", file=sys.stderr)
        print("  python -m pip install lightgbm", file=sys.stderr)
        sys.exit(1)

    args = parse_args()
    data_path = args.data if args.data is not None else auto_find_file("census-bureau.data")
    columns_path = args.columns if args.columns is not None else auto_find_file("census-bureau.columns")
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Reading data from:    {data_path}")
    print(f"Reading columns from: {columns_path}")
    print(f"LightGBM version:     {lgb.__version__}")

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

    X_train, X_test = prepare_lightgbm_matrices(
        train_df=train_df,
        test_df=test_df,
        features=features,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )
    y_train = train_df[TARGET_COL]
    y_test = test_df[TARGET_COL]
    w_train = train_df[WEIGHT_COL]
    w_test = test_df[WEIGHT_COL]

    scale_pos_weight = 1.0 if args.no_class_balance else compute_weighted_scale_pos_weight(y_train, w_train)

    print("\n=== Training LightGBM ===")
    print(f"Model: {MODEL_NAME}")
    print(f"Use Census sample_weight: True")
    print(f"scale_pos_weight: {scale_pos_weight:.4f}" + (" (disabled)" if args.no_class_balance else ""))
    print(f"Categorical features handled natively by LightGBM: {len(categorical_features)}")

    model = LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples,
        subsample=args.subsample,
        subsample_freq=1,
        colsample_bytree=args.colsample_bytree,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        scale_pos_weight=scale_pos_weight,
        random_state=args.random_state,
        n_jobs=-1,
        verbosity=-1,
    )

    callbacks = []
    if args.early_stopping_rounds and args.early_stopping_rounds > 0:
        callbacks.append(lgb.early_stopping(args.early_stopping_rounds, verbose=False))
    callbacks.append(lgb.log_evaluation(period=100))

    model.fit(
        X_train,
        y_train,
        sample_weight=w_train,
        eval_set=[(X_test, y_test)],
        eval_sample_weight=[w_test],
        eval_metric="auc",
        categorical_feature=categorical_features,
        callbacks=callbacks,
    )

    metrics, y_pred, y_score = evaluate_binary_classifier(model, X_test, y_test, w_test)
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
    save_feature_importance(model, importance_path)
    print(f"Saved feature importance: {importance_path}")

    metrics_path = outdir / "classification_metrics_lightgbm.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved LightGBM metrics: {metrics_path}")

    combined_path = merge_with_existing_metrics(outdir, metrics_df)
    if combined_path is not None:
        print(f"Saved combined metrics: {combined_path}")
        print("\n=== Combined model comparison ===")
        combined_display = pd.read_csv(combined_path)

        display_cols = [
            "model",
            "accuracy_weighted",
            "precision_>50K_weighted",
            "recall_>50K_weighted",
            "f1_>50K_weighted",
            "roc_auc_weighted",
            "average_precision_weighted",
            "best_iteration",
        ]

        display_cols = [c for c in display_cols if c in combined_display.columns]
        print(combined_display[display_cols].to_string(index=False))
    else:
        print("No existing outputs/classification_metrics.csv found, so combined metrics were not created.")

    save_run_config(
        args,
        outdir,
        metadata={
            "model_name": MODEL_NAME,
            "data_path": data_path,
            "columns_path": columns_path,
            "n_rows_total": len(df),
            "n_rows_train": len(train_df),
            "n_rows_test": len(test_df),
            "features": features,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "scale_pos_weight": scale_pos_weight,
            "lightgbm_version": lgb.__version__,
        },
    )
    print(f"Saved run config: {outdir / 'classification_lightgbm_run_config.json'}")

    print("\nNext command for business threshold analysis:")
    print(
        "python 05_tune_classification_threshold.py "
        "--predictions outputs/classification_predictions_lightgbm_balanced.csv "
        "--model-name lightgbm_balanced"
    )


if __name__ == "__main__":
    main()
