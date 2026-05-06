#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XGBoost candidate classifier 

This script trains XGBoost as a strong gradient-boosted-tree candidate and saves 
metrics / predictions in exactly the same format used by downstream comparison 
and threshold analysis.

Important evaluation choice:
    The final test set remains the 1995 records. For early stopping, the script
    splits the 1994 training data into model-train and validation subsets. This
    avoids using the 1995 holdout set to select the number of boosting rounds.

Important early-stopping choice:
    XGBoost uses the last metric in eval_metric for early stopping when multiple
    metrics are provided. This script sets eval_metric=["logloss", "auc", "aucpr"]
    so early stopping monitors validation AUC-PR, which is appropriate for the
    rare >50K positive class.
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
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import xgboost as xgb
    from xgboost import XGBClassifier
except ImportError:
    xgb = None
    XGBClassifier = None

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
MODEL_NAME = "xgboost_balanced"
POSITIVE_CLASS_NAME = ">50K"
NEGATIVE_CLASS_NAME = "<=50K"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate an XGBoost income classifier.")
    parser.add_argument("--data", type=Path, default=None, help="Path to census-bureau.data")
    parser.add_argument("--columns", type=Path, default=None, help="Path to census-bureau.columns")
    parser.add_argument("--outdir", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--split", choices=["year", "random"], default="year", help="Train/test split strategy")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test size for random split")
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.2,
        help="Fraction of training split reserved for early-stopping validation. Default: 0.2",
    )
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--sample-rows", type=int, default=None, help="Optional sample size for debugging")
    parser.add_argument("--include-year-feature", action="store_true", help="Include year as model feature")
    parser.add_argument("--n-estimators", type=int, default=1200, help="Maximum boosting rounds")
    parser.add_argument("--learning-rate", type=float, default=0.03, help="Learning rate")
    parser.add_argument("--max-depth", type=int, default=6, help="Maximum tree depth")
    parser.add_argument("--min-child-weight", type=float, default=20.0, help="Minimum child weight")
    parser.add_argument("--subsample", type=float, default=0.85, help="Row subsampling fraction")
    parser.add_argument("--colsample-bytree", type=float, default=0.85, help="Feature subsampling fraction")
    parser.add_argument("--reg-alpha", type=float, default=0.1, help="L1 regularization")
    parser.add_argument("--reg-lambda", type=float, default=2.0, help="L2 regularization")
    parser.add_argument("--gamma", type=float, default=0.0, help="Minimum split loss reduction")
    parser.add_argument("--max-cat-to-onehot", type=int, default=8, help="Native categorical split setting")
    parser.add_argument("--early-stopping-rounds", type=int, default=80, help="Early stopping rounds")
    parser.add_argument("--no-class-balance", action="store_true", help="Disable scale_pos_weight")
    parser.add_argument("--tree-method", choices=["hist", "approx"], default="hist", help="XGBoost tree method")
    parser.add_argument("--device", type=str, default="cpu", help="XGBoost device parameter")
    parser.add_argument("--verbose-eval", type=int, default=100, help="Training log frequency")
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
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find {filename}; pass it explicitly with --data/--columns.")


def read_column_names(columns_path: Path) -> List[str]:
    columns = [line.strip() for line in columns_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not columns:
        raise ValueError(f"No columns found in {columns_path}")
    return columns


def normalize_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if is_object_dtype(df[col]) or is_string_dtype(df[col]):
            df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
            df[col] = df[col].replace({"?": np.nan, "": np.nan})
    return df


def parse_income_label(value: object) -> int:
    text = str(value).strip().replace(".", "")
    text = re.sub(r"\s+", " ", text)
    if text.startswith("50000+") or text in {">50K", "> 50K", ">=50K"}:
        return 1
    if text.startswith("- 50000") or text.startswith("-50000") or text in {"<=50K", "<= 50K", "<50K", "< 50K"}:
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
    if len(df) < before:
        print(f"Dropped {before - len(df):,} rows with missing target/weight/year.")

    if sample_rows is not None and sample_rows < len(df):
        df = df.sample(n=sample_rows, random_state=random_state).copy()
        print(f"Using sampled dataset for debugging: {len(df):,} rows")
    return df


def split_dataset(df: pd.DataFrame, split: str, test_size: float, random_state: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if split == "year":
        train_df = df[df[YEAR_COL] == 94].copy()
        test_df = df[df[YEAR_COL] == 95].copy()
        if train_df.empty or test_df.empty:
            raise ValueError("Year split failed. Expected both year=94 and year=95 records.")
        return train_df, test_df
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COL],
    )
    return train_df.copy(), test_df.copy()


def split_training_validation(train_df: pd.DataFrame, validation_size: float, random_state: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not (0.0 < validation_size < 0.5):
        raise ValueError("--validation-size must be in (0, 0.5).")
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
    features = [col for col in df.columns if col not in exclude]
    numeric_features = [col for col in NUMERIC_FEATURES if col in features]
    categorical_features = [col for col in features if col not in numeric_features]
    return features, numeric_features, categorical_features


def align_categorical_columns(frames: List[pd.DataFrame], categorical_features: List[str]) -> List[pd.DataFrame]:
    aligned = [frame.copy() for frame in frames]
    for col in categorical_features:
        string_frames = [frame[col].astype("string").fillna("Unknown") for frame in aligned]
        categories = pd.Index(pd.concat(string_frames, ignore_index=True).unique())
        if "Unknown" not in categories:
            categories = categories.insert(0, "Unknown")
        dtype = pd.CategoricalDtype(categories=categories, ordered=False)
        for idx, values in enumerate(string_frames):
            aligned[idx][col] = values.astype(dtype)
    return aligned


def prepare_xgboost_matrices(
    model_train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: List[str],
    numeric_features: List[str],
    categorical_features: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X_model_train = model_train_df[features].copy()
    X_valid = valid_df[features].copy()
    X_test = test_df[features].copy()
    for col in numeric_features:
        X_model_train[col] = pd.to_numeric(X_model_train[col], errors="coerce")
        X_valid[col] = pd.to_numeric(X_valid[col], errors="coerce")
        X_test[col] = pd.to_numeric(X_test[col], errors="coerce")
    return align_categorical_columns([X_model_train, X_valid, X_test], categorical_features)


def compute_weighted_scale_pos_weight(y: pd.Series, sample_weight: pd.Series) -> float:
    y_np = y.to_numpy()
    w_np = sample_weight.to_numpy(dtype=float)
    pos_weight = float(np.sum(w_np[y_np == 1]))
    neg_weight = float(np.sum(w_np[y_np == 0]))
    if pos_weight <= 0:
        raise ValueError("Training split has no positive class rows.")
    return neg_weight / pos_weight


def get_best_iteration(model: XGBClassifier) -> object:
    for attr in ["best_iteration", "best_iteration_", "best_ntree_limit"]:
        try:
            value = getattr(model, attr)
            if value is not None:
                return value
        except Exception:
            continue
    try:
        value = getattr(model.get_booster(), "best_iteration", None)
        if value is not None:
            return value
    except Exception:
        pass
    return np.nan


def get_best_score(model: XGBClassifier) -> object:
    for attr in ["best_score", "best_score_"]:
        try:
            value = getattr(model, attr)
            if value is not None:
                return value
        except Exception:
            continue
    try:
        value = getattr(model.get_booster(), "best_score", None)
        if value is not None:
            return value
    except Exception:
        pass
    return np.nan


def get_validation_aucpr_summary(model: XGBClassifier) -> Dict[str, object]:
    try:
        results = model.evals_result()
        validation_key = next(iter(results.keys()))
        aucpr_values = results[validation_key].get("aucpr", [])
        if not aucpr_values:
            return {}
        values = np.asarray(aucpr_values, dtype=float)
        best_idx = int(np.argmax(values))
        return {
            "early_stopping_validation_set": validation_key,
            "early_stopping_metric": "aucpr",
            "validation_best_aucpr_iteration": best_idx,
            "validation_best_aucpr": float(values[best_idx]),
            "validation_final_aucpr": float(values[-1]),
            "validation_rounds_run": int(len(values)),
        }
    except Exception:
        return {}


def predict_positive_scores(model: XGBClassifier, X_test: pd.DataFrame) -> np.ndarray:
    best_iter = get_best_iteration(model)
    if pd.notna(best_iter):
        try:
            return model.predict_proba(X_test, iteration_range=(0, int(best_iter) + 1))[:, 1]
        except TypeError:
            pass
    return model.predict_proba(X_test)[:, 1]


def evaluate_binary_classifier(model: XGBClassifier, X_test: pd.DataFrame, y_test: pd.Series, sample_weight_test: pd.Series) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    y_score = predict_positive_scores(model, X_test)
    y_pred = (y_score >= 0.5).astype(int)
    metrics: Dict[str, float] = {
        "model": MODEL_NAME,
        "accuracy_weighted": accuracy_score(y_test, y_pred, sample_weight=sample_weight_test),
        "precision_>50K_weighted": precision_score(y_test, y_pred, sample_weight=sample_weight_test, zero_division=0),
        "recall_>50K_weighted": recall_score(y_test, y_pred, sample_weight=sample_weight_test, zero_division=0),
        "f1_>50K_weighted": f1_score(y_test, y_pred, sample_weight=sample_weight_test, zero_division=0),
    }
    try:
        metrics["roc_auc_weighted"] = roc_auc_score(y_test, y_score, sample_weight=sample_weight_test)
    except ValueError:
        metrics["roc_auc_weighted"] = np.nan
    try:
        metrics["average_precision_weighted"] = average_precision_score(y_test, y_score, sample_weight=sample_weight_test)
    except ValueError:
        metrics["average_precision_weighted"] = np.nan
    best_iter = get_best_iteration(model)
    metrics["best_iteration"] = int(best_iter) if pd.notna(best_iter) else np.nan
    best_score = get_best_score(model)
    metrics["best_score_aucpr"] = float(best_score) if best_score is not None and pd.notna(best_score) else np.nan
    metrics.update(get_validation_aucpr_summary(model))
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


def save_feature_importance(model: XGBClassifier, outpath: Path) -> None:
    booster = model.get_booster()
    feature_names = booster.feature_names or list(getattr(model, "feature_names_in_", []))
    importance_types = ["weight", "gain", "cover", "total_gain", "total_cover"]
    frames = []
    for importance_type in importance_types:
        scores = booster.get_score(importance_type=importance_type)
        frames.append(pd.DataFrame({"feature": list(scores.keys()), f"importance_{importance_type}": list(scores.values())}))
    if feature_names:
        importance = pd.DataFrame({"feature": feature_names})
    else:
        features = sorted(set().union(*[set(frame["feature"]) for frame in frames if not frame.empty]))
        importance = pd.DataFrame({"feature": features})
    for frame in frames:
        importance = importance.merge(frame, on="feature", how="left")
    for col in importance.columns:
        if col.startswith("importance_"):
            importance[col] = importance[col].fillna(0.0)
    if "importance_total_gain" in importance.columns:
        total_gain = float(importance["importance_total_gain"].sum())
        importance["importance_total_gain_pct"] = importance["importance_total_gain"] / total_gain if total_gain > 0 else np.nan
        sort_cols = ["importance_total_gain", "importance_gain", "importance_weight"]
    else:
        sort_cols = [col for col in importance.columns if col.startswith("importance_")]
    importance = importance.sort_values(sort_cols, ascending=False)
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


def merge_with_existing_metrics(outdir: Path, xgb_metrics_df: pd.DataFrame) -> Tuple[Optional[Path], Path]:
    candidate_paths = [
        outdir / "classification_metrics.csv",
        outdir / "classification_metrics_lightgbm.csv",
        outdir / "classification_metrics_xgboost.csv",
    ]
    frames = []
    for path in candidate_paths:
        if path.exists():
            try:
                frames.append(pd.read_csv(path))
            except Exception as exc:
                print(f"Warning: could not read existing metrics file {path}: {exc}")
    frames.append(xgb_metrics_df)
    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["model"], keep="last")
    if "average_precision_weighted" in combined.columns:
        combined = combined.sort_values("average_precision_weighted", ascending=False)
    elif "f1_>50K_weighted" in combined.columns:
        combined = combined.sort_values("f1_>50K_weighted", ascending=False)
    plus_path = None
    if any(path.exists() for path in candidate_paths):
        plus_path = outdir / "classification_metrics_plus_xgboost.csv"
        combined.to_csv(plus_path, index=False)
    all_path = outdir / "classification_metrics_all_models.csv"
    combined.to_csv(all_path, index=False)
    return plus_path, all_path


def save_run_config(args: argparse.Namespace, outdir: Path, metadata: Dict[str, object]) -> None:
    config = vars(args).copy()
    config.update(metadata)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}
    (outdir / "classification_xgboost_run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def main() -> None:
    if XGBClassifier is None or xgb is None:
        print("XGBoost is not installed. Install it with: python -m pip install xgboost", file=sys.stderr)
        sys.exit(1)

    args = parse_args()
    data_path = args.data if args.data is not None else auto_find_file("census-bureau.data")
    columns_path = args.columns if args.columns is not None else auto_find_file("census-bureau.columns")
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Reading data from:    {data_path}")
    print(f"Reading columns from: {columns_path}")
    print(f"XGBoost version:      {xgb.__version__}")

    df = load_dataset(data_path, columns_path, args.sample_rows, args.random_state)
    train_df, test_df = split_dataset(df, args.split, args.test_size, args.random_state)
    print_dataset_summary(df, train_df, test_df)

    if args.split == "year" and args.include_year_feature:
        print("\nWarning: year is used as both split key and model feature.")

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

    X_model_train, X_valid, X_test = prepare_xgboost_matrices(
        model_train_df=model_train_df,
        valid_df=valid_df,
        test_df=test_df,
        features=features,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )
    y_model_train = model_train_df[TARGET_COL]
    y_valid = valid_df[TARGET_COL]
    y_test = test_df[TARGET_COL]
    w_model_train = model_train_df[WEIGHT_COL]
    w_valid = valid_df[WEIGHT_COL]
    w_test = test_df[WEIGHT_COL]

    scale_pos_weight = 1.0 if args.no_class_balance else compute_weighted_scale_pos_weight(y_model_train, w_model_train)

    print("\n=== Training XGBoost ===")
    print(f"Model: {MODEL_NAME}")
    print("Use Census sample_weight: True")
    print(f"scale_pos_weight: {scale_pos_weight:.4f}" + (" (disabled)" if args.no_class_balance else ""))
    print(f"Native categorical features: {len(categorical_features)}")
    print(f"tree_method: {args.tree_method}")
    print(f"device: {args.device}")
    print("Early stopping monitor: validation aucpr")

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric=["logloss", "auc", "aucpr"],
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        min_child_weight=args.min_child_weight,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        gamma=args.gamma,
        scale_pos_weight=scale_pos_weight,
        tree_method=args.tree_method,
        enable_categorical=True,
        max_cat_to_onehot=args.max_cat_to_onehot,
        device=args.device,
        random_state=args.random_state,
        n_jobs=-1,
        early_stopping_rounds=args.early_stopping_rounds if args.early_stopping_rounds > 0 else None,
    )

    verbose = args.verbose_eval if args.verbose_eval and args.verbose_eval > 0 else False
    model.fit(
        X_model_train,
        y_model_train,
        sample_weight=w_model_train,
        eval_set=[(X_valid, y_valid)],
        sample_weight_eval_set=[w_valid],
        verbose=verbose,
    )

    metrics, y_pred, y_score = evaluate_binary_classifier(model, X_test, y_test, w_test)
    metrics_df = pd.DataFrame([metrics])

    print("\nWeighted metrics at default threshold 0.50:")
    for key, value in metrics.items():
        if key == "model":
            continue
        print(f"  {key}: {value:.6f}" if isinstance(value, float) else f"  {key}: {value}")

    print("\nUnweighted classification report at default threshold 0.50:")
    print(classification_report(y_test, y_pred, target_names=[NEGATIVE_CLASS_NAME, POSITIVE_CLASS_NAME], zero_division=0))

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

    model_path = outdir / "classification_xgboost_model.json"
    model.save_model(model_path)
    print(f"Saved XGBoost model: {model_path}")

    metrics_path = outdir / "classification_metrics_xgboost.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved XGBoost metrics: {metrics_path}")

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
            "n_rows_train": len(train_df),
            "n_rows_model_train": len(model_train_df),
            "n_rows_validation": len(valid_df),
            "n_rows_test": len(test_df),
            "features": features,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "scale_pos_weight": scale_pos_weight,
            "xgboost_version": xgb.__version__,
            "early_stopping_metric": "aucpr",
        },
    )
    print(f"Saved run config: {outdir / 'classification_xgboost_run_config.json'}")


if __name__ == "__main__":
    main()
