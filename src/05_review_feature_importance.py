#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Feature-importance review for the final CatBoost classifier and candidate tree
models. This step turns raw model-importance CSVs into report-ready tables and
figures.

Main interpretation source:
    CatBoost feature importance, because CatBoost is the selected final model and
    it keeps categorical variables at the original feature level.

Auxiliary evidence:
    LightGBM, XGBoost, Random Forest, and Logistic Regression importance outputs
    are normalized and grouped to check whether the same broad feature families
    appear consistently across models.

Run after model comparison / final classifier:
    python src/05_review_feature_importance.py
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTDIR = ROOT_DIR / "outputs"

IMPORTANCE_SPECS = {
    "catboost": {
        "path": "classification_feature_importance_catboost_balanced.csv",
        "feature_col": "feature",
        "importance_candidates": ["importance_pct", "importance_prediction_values_change"],
    },
    "xgboost": {
        "path": "classification_feature_importance_xgboost_balanced.csv",
        "feature_col": "feature",
        "importance_candidates": ["importance_total_gain_pct", "importance_total_gain", "importance_gain"],
    },
    "lightgbm": {
        "path": "classification_feature_importance_lightgbm_balanced.csv",
        "feature_col": "feature",
        "importance_candidates": ["importance_gain_pct", "importance_gain", "importance_split"],
    },
    "random_forest": {
        "path": "classification_feature_importance_random_forest_balanced.csv",
        "feature_col": "feature",
        "importance_candidates": ["importance"],
    },
    "logistic_regression": {
        "path": "classification_feature_importance_logistic_regression_balanced.csv",
        "feature_col": "feature",
        "importance_candidates": ["abs_coefficient", "coefficient"],
    },
}

FEATURE_GROUP_RULES = [
    ("Employment intensity", ["weeks worked", "full or part time", "class of worker", "num persons worked", "labor union", "own business", "self employed"]),
    ("Occupation / industry", ["occupation", "industry"]),
    ("Education", ["education", "enroll", "school"]),
    ("Financial signals", ["capital gains", "capital losses", "dividends", "stocks", "wage per hour"]),
    ("Household / marital", ["marital", "household", "family", "spouse", "tax filer", "persons"]),
    ("Demographics", ["age", "sex", "race", "hispanic"]),
    ("Migration / citizenship", ["migration", "residence", "citizenship", "country of birth", "sunbelt"]),
    ("Veteran / program participation", ["veterans", "ssi", "welfare", "unemployment", "medicare"]),
]

# Useful for recovering original feature names from one-hot sklearn features.
KNOWN_FEATURE_PREFIXES = [
    "detailed household summary in household",
    "detailed household and family stat",
    "full or part time employment stat",
    "family members under 18",
    "major occupation code",
    "major industry code",
    "detailed occupation recode",
    "detailed industry recode",
    "class of worker",
    "marital stat",
    "tax filer stat",
    "education",
    "sex",
    "race",
    "hispanic origin",
    "member of a labor union",
    "own business or self employed",
    "veterans benefits",
    "country of birth father",
    "country of birth mother",
    "country of birth self",
    "citizenship",
    "weeks worked in year",
    "num persons worked for employer",
    "wage per hour",
    "capital gains",
    "capital losses",
    "dividends from stocks",
    "age",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Review and summarize model feature importance outputs.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR, help="Output directory. Default: outputs/")
    parser.add_argument("--top-n", type=int, default=20, help="Number of top CatBoost features to plot. Default: 20")
    return parser.parse_args()


def clean_feature_name(raw: str) -> str:
    text = str(raw)
    text = re.sub(r"^(num|cat)__", "", text)
    text = text.replace("cat__", "").replace("num__", "")
    text = text.replace("_", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def infer_base_feature(raw: str) -> str:
    cleaned = clean_feature_name(raw).lower()
    for prefix in sorted(KNOWN_FEATURE_PREFIXES, key=len, reverse=True):
        if cleaned.startswith(prefix.lower()):
            return prefix
    # Common sklearn one-hot format after get_feature_names_out can look like
    # education_Bachelors degree. If no known prefix matched, keep text before a
    # long category suffix only as a fallback.
    return clean_feature_name(raw)


def infer_feature_group(feature: str) -> str:
    text = feature.lower()
    for group, keywords in FEATURE_GROUP_RULES:
        if any(k in text for k in keywords):
            return group
    return "Other"


def choose_importance_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def load_one_model_importance(model_name: str, spec: Dict[str, object], outdir: Path) -> pd.DataFrame:
    path = outdir / str(spec["path"])
    if not path.exists():
        print(f"Warning: missing feature-importance file for {model_name}: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)
    feature_col = str(spec["feature_col"])
    if feature_col not in df.columns:
        print(f"Warning: {path} does not contain feature column {feature_col!r}")
        return pd.DataFrame()

    importance_col = choose_importance_column(df, list(spec["importance_candidates"]))
    if importance_col is None:
        print(f"Warning: no supported importance column found in {path}")
        return pd.DataFrame()

    result = pd.DataFrame(
        {
            "model": model_name,
            "raw_feature": df[feature_col].astype(str),
            "raw_importance": pd.to_numeric(df[importance_col], errors="coerce").abs(),
            "importance_source_column": importance_col,
        }
    ).dropna(subset=["raw_importance"])

    total = float(result["raw_importance"].sum())
    result["normalized_importance"] = result["raw_importance"] / total if total > 0 else np.nan
    result["base_feature"] = result["raw_feature"].map(infer_base_feature)
    result["feature_group"] = result["base_feature"].map(infer_feature_group)
    result["source_file"] = str(path)
    return result


def load_all_importances(outdir: Path) -> pd.DataFrame:
    frames = []
    for model_name, spec in IMPORTANCE_SPECS.items():
        frame = load_one_model_importance(model_name, spec, outdir)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise FileNotFoundError("No feature-importance files were found. Run model comparison first.")
    return pd.concat(frames, ignore_index=True)


def build_cross_model_summary(review: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        review.groupby(["base_feature", "feature_group"], dropna=False)
        .agg(
            mean_normalized_importance=("normalized_importance", "mean"),
            max_normalized_importance=("normalized_importance", "max"),
            models_present=("model", lambda s: ", ".join(sorted(set(s)))),
            model_count=("model", lambda s: len(set(s))),
        )
        .reset_index()
    )
    return grouped.sort_values(
        ["mean_normalized_importance", "max_normalized_importance", "model_count"],
        ascending=False,
    ).reset_index(drop=True)


def build_group_summary(review: pd.DataFrame) -> pd.DataFrame:
    summary = (
        review.groupby(["model", "feature_group"], dropna=False)["normalized_importance"]
        .sum()
        .reset_index()
    )
    pivot = summary.pivot_table(index="feature_group", columns="model", values="normalized_importance", fill_value=0)
    pivot["mean_across_models"] = pivot.mean(axis=1)
    return pivot.reset_index().sort_values("mean_across_models", ascending=False)


def save_top_catboost_plot(cat_top: pd.DataFrame, outpath: Path) -> None:
    if cat_top.empty:
        return
    plot_df = cat_top.sort_values("normalized_importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(plot_df))))
    ax.barh(plot_df["base_feature"], plot_df["normalized_importance"] * 100)
    ax.set_xlabel("CatBoost feature importance (%)")
    ax.set_ylabel("Feature")
    ax.set_title("Top CatBoost Feature Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def write_text_summary(
    outpath: Path,
    cat_top: pd.DataFrame,
    group_summary: pd.DataFrame,
    cross_model: pd.DataFrame,
) -> None:
    lines = []
    lines.append("Feature Importance Review")
    lines.append("=" * 31)
    lines.append("")
    lines.append("Main interpretation source: final CatBoost model.")
    lines.append("Feature importance is interpreted as predictive importance, not causal impact.")
    lines.append("")
    if not cat_top.empty:
        lines.append("Top CatBoost features:")
        for _, row in cat_top.head(15).iterrows():
            lines.append(
                f"- {row['base_feature']} ({row['feature_group']}): "
                f"{100.0 * row['normalized_importance']:.2f}% normalized importance"
            )
        lines.append("")
    if not group_summary.empty:
        lines.append("Most important feature groups across available models:")
        for _, row in group_summary.head(8).iterrows():
            lines.append(f"- {row['feature_group']}: mean normalized importance {100.0 * row['mean_across_models']:.2f}%")
        lines.append("")
    if not cross_model.empty:
        lines.append("Cross-model recurring top features:")
        for _, row in cross_model.head(12).iterrows():
            lines.append(
                f"- {row['base_feature']} ({row['feature_group']}): "
                f"seen in {int(row['model_count'])} model(s); models={row['models_present']}"
            )
        lines.append("")
    lines.append("Suggested report wording:")
    lines.append(
        "The feature-importance review shows that the final model primarily relies on employment intensity, "
        "occupation/industry, education, household structure, financial signals, and demographic variables. "
        "These drivers are consistent with the EDA and business intuition for an income classification task. "
        "However, feature importance should be treated as predictive explanation rather than causal evidence."
    )
    outpath.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    outdir = args.outdir if args.outdir.is_absolute() else ROOT_DIR / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    review = load_all_importances(outdir)
    review_path = outdir / "feature_importance_review.csv"
    review.to_csv(review_path, index=False)

    catboost_rows = review[review["model"] == "catboost"].copy()
    cat_top = catboost_rows.sort_values("normalized_importance", ascending=False).head(args.top_n)
    cat_top_path = outdir / "feature_importance_top_catboost.csv"
    cat_top.to_csv(cat_top_path, index=False)

    cross_model = build_cross_model_summary(review)
    cross_path = outdir / "feature_importance_cross_model_top_features.csv"
    cross_model.to_csv(cross_path, index=False)

    group_summary = build_group_summary(review)
    group_path = outdir / "feature_importance_group_summary.csv"
    group_summary.to_csv(group_path, index=False)

    plot_path = outdir / "feature_importance_top_catboost.png"
    save_top_catboost_plot(cat_top, plot_path)

    text_path = outdir / "feature_importance_review.txt"
    write_text_summary(text_path, cat_top, group_summary, cross_model)

    print("Feature-importance review completed.")
    print(f"Saved detailed review: {review_path}")
    print(f"Saved top CatBoost features: {cat_top_path}")
    print(f"Saved cross-model top features: {cross_path}")
    print(f"Saved group summary: {group_path}")
    print(f"Saved CatBoost top-feature plot: {plot_path}")
    print(f"Saved text summary: {text_path}")
    print("\n=== Top CatBoost features ===")
    if not cat_top.empty:
        cols = ["base_feature", "feature_group", "normalized_importance"]
        display = cat_top[cols].copy()
        display["normalized_importance_pct"] = display.pop("normalized_importance") * 100
        print(display.to_string(index=False))


if __name__ == "__main__":
    main()
