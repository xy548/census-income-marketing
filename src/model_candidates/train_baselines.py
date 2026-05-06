#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baseline classification pipeline

Goal:
    Predict whether a person's income label is > $50K using demographic and
    employment-related variables.

Default split:
    Train on 1994 records and test on 1995 records.

Important modeling choice:
    The census `weight` column is NOT used as a feature. It is used as
    sample_weight during model fitting and evaluation because each row
    represents a weighted portion of the general population.

Outputs:
    outputs/classification_metrics.csv
    outputs/classification_confusion_matrix_<model>.png
    outputs/classification_feature_importance_<model>.csv
    outputs/classification_predictions_<model>.csv

Run:
    python train_baselines.py

Optional fast smoke test:
    python train_baselines.py --sample-rows 30000 --skip-tree
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)


# These fields are genuinely numeric / continuous-ish for this dataset.
# The detailed industry / occupation recodes are numeric-looking but categorical,
# so we intentionally leave them out of this list.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate baseline income classifiers for the census take-home project."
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
        help="Optional random sample size for faster local debugging. Default: use full dataset.",
    )
    parser.add_argument(
        "--include-year-feature",
        action="store_true",
        help="Include year as a model feature. Default: exclude year when it is used for splitting.",
    )
    parser.add_argument(
        "--skip-tree",
        action="store_true",
        help="Skip RandomForest model and only run Dummy + LogisticRegression.",
    )
    parser.add_argument(
        "--rf-estimators",
        type=int,
        default=120,
        help="Number of trees for RandomForest. Default: 120",
    )
    return parser.parse_args()


def auto_find_file(filename: str) -> Path:
    """Search common project locations for a file."""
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


def normalize_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace in string columns and normalize '?' to missing."""
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
        df[col] = df[col].replace({"?": np.nan, "": np.nan})
    return df


def parse_income_label(value: object) -> int:
    """Map raw census labels to 0/1.

    Raw examples in this project:
        '- 50000.' -> 0
        '50000+.'  -> 1
    """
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
    df = normalize_object_columns(df)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COL}")
    if WEIGHT_COL not in df.columns:
        raise ValueError(f"Missing weight column: {WEIGHT_COL}")
    if YEAR_COL not in df.columns:
        raise ValueError(f"Missing year column: {YEAR_COL}")

    df[TARGET_COL] = df[TARGET_COL].map(parse_income_label).astype(int)
    df[WEIGHT_COL] = pd.to_numeric(df[WEIGHT_COL], errors="coerce")
    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce").astype("Int64")

    # Convert known numeric fields. Everything else is treated as categorical.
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


def make_feature_lists(df: pd.DataFrame, include_year_feature: bool) -> Tuple[List[str], List[str], List[str]]:
    exclude = {TARGET_COL, WEIGHT_COL}
    if not include_year_feature:
        exclude.add(YEAR_COL)

    features = [c for c in df.columns if c not in exclude]
    numeric_features = [c for c in NUMERIC_FEATURES if c in features]
    categorical_features = [c for c in features if c not in numeric_features]

    return features, numeric_features, categorical_features


def make_onehot_encoder() -> OneHotEncoder:
    """Support both newer and older scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", make_onehot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def split_dataset(
    df: pd.DataFrame,
    split: str,
    test_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if split == "year":
        train_df = df[df[YEAR_COL] == 94].copy()
        test_df = df[df[YEAR_COL] == 95].copy()
        if train_df.empty or test_df.empty:
            raise ValueError(
                "Year split failed. Expected both year=94 and year=95 records. "
                "Try --split random."
            )
        return train_df, test_df

    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COL],
    )
    return train_df.copy(), test_df.copy()


def evaluate_binary_classifier(
    model_name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sample_weight_test: pd.Series,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    y_pred = pipeline.predict(X_test)

    if hasattr(pipeline, "predict_proba"):
        y_score = pipeline.predict_proba(X_test)[:, 1]
    elif hasattr(pipeline, "decision_function"):
        y_score = pipeline.decision_function(X_test)
    else:
        y_score = y_pred

    metrics = {
        "model": model_name,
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

    # AUC metrics can fail if one class is absent in a tiny debug sample.
    try:
        metrics["roc_auc_weighted"] = roc_auc_score(
            y_test, y_score, sample_weight=sample_weight_test
        )
    except ValueError:
        metrics["roc_auc_weighted"] = np.nan

    try:
        metrics["average_precision_weighted"] = average_precision_score(
            y_test, y_score, sample_weight=sample_weight_test
        )
    except ValueError:
        metrics["average_precision_weighted"] = np.nan

    return metrics, y_pred, y_score


def save_confusion_matrix_plot(
    cm: np.ndarray,
    model_name: str,
    outpath: Path,
) -> None:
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


def get_feature_names(pipeline: Pipeline) -> List[str]:
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocess"]
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        # Fallback for older sklearn versions.
        names: List[str] = []
        for name, transformer, cols in preprocessor.transformers_:
            if name == "num":
                names.extend([f"num__{c}" for c in cols])
            elif name == "cat":
                try:
                    ohe = transformer.named_steps["onehot"]
                    ohe_names = ohe.get_feature_names(cols)
                    names.extend([f"cat__{n}" for n in ohe_names])
                except Exception:
                    names.extend([f"cat__{c}" for c in cols])
        return names


def save_logistic_coefficients(pipeline: Pipeline, outpath: Path) -> None:
    model: LogisticRegression = pipeline.named_steps["model"]
    feature_names = get_feature_names(pipeline)
    coef = model.coef_.ravel()

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coef,
            "abs_coefficient": np.abs(coef),
            "direction": np.where(coef >= 0, "pushes_toward_>50K", "pushes_toward_<=50K"),
        }
    ).sort_values("abs_coefficient", ascending=False)

    importance.to_csv(outpath, index=False)


def save_tree_feature_importance(pipeline: Pipeline, outpath: Path) -> None:
    model: RandomForestClassifier = pipeline.named_steps["model"]
    feature_names = get_feature_names(pipeline)
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance.to_csv(outpath, index=False)


def print_dataset_summary(df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    def weighted_rate(part: pd.DataFrame) -> float:
        return np.average(part[TARGET_COL], weights=part[WEIGHT_COL])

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


def save_run_config(args: argparse.Namespace, outdir: Path, metadata: Dict[str, object]) -> None:
    config = vars(args).copy()
    config.update(metadata)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    (outdir / "classification_run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    data_path = args.data if args.data is not None else auto_find_file("census-bureau.data")
    columns_path = args.columns if args.columns is not None else auto_find_file("census-bureau.columns")
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Reading data from:    {data_path}")
    print(f"Reading columns from: {columns_path}")

    df = load_dataset(data_path, columns_path, args.sample_rows, args.random_state)
    train_df, test_df = split_dataset(df, args.split, args.test_size, args.random_state)
    print_dataset_summary(df, train_df, test_df)

    include_year_feature = args.include_year_feature
    if args.split == "year" and args.include_year_feature:
        print(
            "\nWarning: You are using year as both split key and feature. "
            "This is usually not recommended for the year-based baseline."
        )

    features, numeric_features, categorical_features = make_feature_lists(df, include_year_feature)
    print("\n=== Feature setup ===")
    print(f"Total features: {len(features)}")
    print(f"Numeric features: {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")
    print(f"Excluded from X: {TARGET_COL}, {WEIGHT_COL}" + ("" if include_year_feature else f", {YEAR_COL}"))

    X_train = train_df[features]
    y_train = train_df[TARGET_COL]
    w_train = train_df[WEIGHT_COL]

    X_test = test_df[features]
    y_test = test_df[TARGET_COL]
    w_test = test_df[WEIGHT_COL]

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    models: Dict[str, Pipeline] = {
        "dummy_most_frequent": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "logistic_regression_balanced": Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "model",
                    LogisticRegression(
                        max_iter=3000,
                        solver="saga",
                        penalty="l2",
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=args.random_state,
                    ),
                ),
            ]
        ),
    }

    if not args.skip_tree:
        models["random_forest_balanced"] = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=args.rf_estimators,
                        min_samples_leaf=20,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=args.random_state,
                    ),
                ),
            ]
        )

    all_metrics: List[Dict[str, float]] = []

    for model_name, pipeline in models.items():
        print(f"\n=== Training {model_name} ===")

        # DummyClassifier does not need sample_weight for a useful majority baseline,
        # but passing it is harmless and keeps the interface consistent.
        pipeline.fit(X_train, y_train, model__sample_weight=w_train)

        metrics, y_pred, y_score = evaluate_binary_classifier(
            model_name, pipeline, X_test, y_test, w_test
        )
        all_metrics.append(metrics)

        print("\nWeighted metrics:")
        for k, v in metrics.items():
            if k == "model":
                continue
            print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

        print("\nUnweighted classification report:")
        print(
            classification_report(
                y_test,
                y_pred,
                target_names=[NEGATIVE_CLASS_NAME, POSITIVE_CLASS_NAME],
                zero_division=0,
            )
        )

        cm_weighted = confusion_matrix(y_test, y_pred, sample_weight=w_test, labels=[0, 1])
        cm_path = outdir / f"classification_confusion_matrix_{model_name}.png"
        save_confusion_matrix_plot(cm_weighted, model_name, cm_path)
        print(f"Saved confusion matrix: {cm_path}")

        pred_path = outdir / f"classification_predictions_{model_name}.csv"
        pd.DataFrame(
            {
                "y_true": y_test.to_numpy(),
                "y_pred": y_pred,
                "score_or_probability_>50K": y_score,
                "sample_weight": w_test.to_numpy(),
            }
        ).to_csv(pred_path, index=False)
        print(f"Saved predictions: {pred_path}")

        if model_name.startswith("logistic_regression"):
            importance_path = outdir / f"classification_feature_importance_{model_name}.csv"
            save_logistic_coefficients(pipeline, importance_path)
            print(f"Saved logistic coefficients: {importance_path}")
        elif model_name.startswith("random_forest"):
            importance_path = outdir / f"classification_feature_importance_{model_name}.csv"
            save_tree_feature_importance(pipeline, importance_path)
            print(f"Saved tree feature importance: {importance_path}")

    metrics_df = pd.DataFrame(all_metrics).sort_values("f1_>50K_weighted", ascending=False)
    metrics_path = outdir / "classification_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    save_run_config(
        args,
        outdir,
        metadata={
            "data_path": data_path,
            "columns_path": columns_path,
            "n_rows_total": len(df),
            "n_rows_train": len(train_df),
            "n_rows_test": len(test_df),
            "features": features,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
        },
    )

    print("\n=== Final model comparison ===")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved run config: {outdir / 'classification_run_config.json'}")


if __name__ == "__main__":
    main()
