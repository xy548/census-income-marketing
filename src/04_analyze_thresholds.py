#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Threshold and targeting analysis 

Purpose:
    The classifier from 03_train_final_classifier.py outputs a probability-like
    score for whether a person earns > $50K. For a marketing use case, the client
    does not have to use the default 0.50 threshold. This script converts model
    scores into practical targeting strategies:

        1. threshold-based decisions, e.g. score >= 0.50
        2. top-X%-of-population targeting, e.g. target the top 10% ranked by score
        3. decile lift analysis, e.g. how much richer the top decile is than average

Expected input:
    outputs/classification_predictions_catboost_balanced.csv

Expected columns:
    y_true
    score_or_probability_>50K
    sample_weight

Outputs:
    outputs/classification_threshold_metrics.csv
    outputs/classification_top_percent_metrics.csv
    outputs/classification_decile_lift.csv
    outputs/classification_precision_recall_by_threshold.png
    outputs/classification_top_percent_tradeoff.png
    outputs/classification_lift_chart.png
    outputs/classification_threshold_recommendations.txt

Run:
    python src/04_analyze_thresholds.py

Optional:
    python src/04_analyze_thresholds.py \
        --predictions outputs/classification_predictions_catboost_balanced.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DEFAULT_MODEL_NAME = "catboost_balanced"
NEGATIVE_CLASS_NAME = "<=50K"
POSITIVE_CLASS_NAME = ">50K"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune classification thresholds and create marketing targeting/lift analysis."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help=(
            "Path to predictions CSV from 03_train_final_classifier.py. "
            "Default: outputs/classification_predictions_catboost_balanced.csv"
        ),
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("outputs"),
        help="Directory where output artifacts will be saved. Default: outputs/",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Model name used in report text. Default: {DEFAULT_MODEL_NAME}",
    )
    parser.add_argument(
        "--threshold-step",
        type=float,
        default=0.01,
        help="Step size for threshold grid. Default: 0.01",
    )
    parser.add_argument(
        "--top-pcts",
        type=float,
        nargs="*",
        default=[1, 2, 5, 10, 15, 20, 25, 30, 40, 50],
        help="Population percentages to evaluate as top-X%% targeting strategies.",
    )
    return parser.parse_args()


def auto_find_predictions(model_name: str, outdir: Path) -> Path:
    candidates = [
        outdir / f"classification_predictions_{model_name}.csv",
        Path("outputs") / f"classification_predictions_{model_name}.csv",
        Path(f"classification_predictions_{model_name}.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find the predictions CSV. Run 03_train_final_classifier.py first, "
        "or pass the file explicitly with --predictions. Expected something like: "
        f"outputs/classification_predictions_{model_name}.csv"
    )


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"y_true", "score_or_probability_>50K", "sample_weight"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    df = df.rename(columns={"score_or_probability_>50K": "score"}).copy()
    df["y_true"] = pd.to_numeric(df["y_true"], errors="coerce").astype("Int64")
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["sample_weight"] = pd.to_numeric(df["sample_weight"], errors="coerce")
    df = df.dropna(subset=["y_true", "score", "sample_weight"]).copy()
    df["y_true"] = df["y_true"].astype(int)

    if not set(df["y_true"].unique()).issubset({0, 1}):
        raise ValueError("y_true must contain binary 0/1 labels.")
    if len(df) == 0:
        raise ValueError("No valid prediction rows found after cleaning.")

    # Keep score in [0, 1] if the input is a probability. If a future model provides
    # slightly out-of-range values due to numerical issues, clipping keeps the plots sane.
    df["score"] = df["score"].clip(0, 1)
    return df


def weighted_base_rate(y_true: pd.Series, sample_weight: pd.Series) -> float:
    return float(np.average(y_true.to_numpy(), weights=sample_weight.to_numpy()))


def weighted_target_share(y_pred: np.ndarray, sample_weight: np.ndarray) -> float:
    total_weight = float(np.sum(sample_weight))
    if total_weight <= 0:
        return np.nan
    return float(np.sum(sample_weight[y_pred == 1]) / total_weight)


def safe_divide(num: float, den: float) -> float:
    return float(num / den) if den != 0 else np.nan


def evaluate_selection(
    y_true: np.ndarray,
    y_selected: np.ndarray,
    sample_weight: np.ndarray,
    base_rate: float,
    strategy: str,
    cutoff_value: float,
) -> Dict[str, float | str]:
    """Evaluate a binary marketing selection mask with weighted metrics."""
    target_share = weighted_target_share(y_selected, sample_weight)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_selected,
        sample_weight=sample_weight,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(y_true, y_selected, sample_weight=sample_weight, zero_division=0)
    recall = recall_score(y_true, y_selected, sample_weight=sample_weight, zero_division=0)
    f1 = f1_score(y_true, y_selected, sample_weight=sample_weight, zero_division=0)
    accuracy = accuracy_score(y_true, y_selected, sample_weight=sample_weight)

    return {
        "strategy": strategy,
        "cutoff_value": cutoff_value,
        "target_share_weighted": target_share,
        "target_share_pct_weighted": 100.0 * target_share,
        "accuracy_weighted": accuracy,
        "precision_>50K_weighted": precision,
        "recall_>50K_weighted": recall,
        "f1_>50K_weighted": f1,
        "lift_vs_base_rate": safe_divide(precision, base_rate),
        "tp_weighted": tp,
        "fp_weighted": fp,
        "tn_weighted": tn,
        "fn_weighted": fn,
    }


def make_threshold_metrics(df: pd.DataFrame, threshold_step: float) -> pd.DataFrame:
    y_true = df["y_true"].to_numpy()
    score = df["score"].to_numpy()
    sample_weight = df["sample_weight"].to_numpy()
    base_rate = weighted_base_rate(df["y_true"], df["sample_weight"])

    if threshold_step <= 0 or threshold_step > 0.5:
        raise ValueError("--threshold-step must be in the interval (0, 0.5].")

    thresholds = np.arange(0.0, 1.0 + threshold_step, threshold_step)
    thresholds = np.unique(np.clip(np.r_[thresholds, 0.5], 0.0, 1.0))

    rows: List[Dict[str, float | str]] = []
    for threshold in thresholds:
        y_pred = (score >= threshold).astype(int)
        rows.append(
            evaluate_selection(
                y_true=y_true,
                y_selected=y_pred,
                sample_weight=sample_weight,
                base_rate=base_rate,
                strategy="score_threshold",
                cutoff_value=float(threshold),
            )
        )

    return pd.DataFrame(rows)


def select_top_weighted_pct(df: pd.DataFrame, top_pct: float) -> np.ndarray:
    """Return a 0/1 vector selecting approximately the top weighted population share."""
    if top_pct <= 0 or top_pct > 100:
        raise ValueError("top_pct values must be in the interval (0, 100].")

    ordered = df[["score", "sample_weight"]].copy()
    ordered["original_index"] = np.arange(len(ordered))
    ordered = ordered.sort_values(["score", "original_index"], ascending=[False, True]).reset_index(drop=True)

    total_weight = float(ordered["sample_weight"].sum())
    target_weight = total_weight * (top_pct / 100.0)
    ordered["cum_weight"] = ordered["sample_weight"].cumsum()

    # Include rows until the cumulative weighted share reaches the requested size.
    selected_sorted = ordered["cum_weight"] <= target_weight
    if not selected_sorted.any():
        selected_sorted.iloc[0] = True
    else:
        # Include the crossing row to avoid under-selecting the requested population.
        crossing_candidates = np.flatnonzero(~selected_sorted.to_numpy())
        if len(crossing_candidates) > 0:
            selected_sorted.iloc[crossing_candidates[0]] = True

    selected = np.zeros(len(df), dtype=int)
    selected[ordered.loc[selected_sorted, "original_index"].to_numpy()] = 1
    return selected


def make_top_percent_metrics(df: pd.DataFrame, top_pcts: Iterable[float]) -> pd.DataFrame:
    y_true = df["y_true"].to_numpy()
    sample_weight = df["sample_weight"].to_numpy()
    base_rate = weighted_base_rate(df["y_true"], df["sample_weight"])

    rows: List[Dict[str, float | str]] = []
    for top_pct in top_pcts:
        selected = select_top_weighted_pct(df, top_pct)
        row = evaluate_selection(
            y_true=y_true,
            y_selected=selected,
            sample_weight=sample_weight,
            base_rate=base_rate,
            strategy="top_weighted_population_pct",
            cutoff_value=float(top_pct),
        )
        row["requested_top_pct"] = float(top_pct)
        rows.append(row)

    result = pd.DataFrame(rows)
    # Put requested_top_pct near the front for readability.
    front = ["strategy", "requested_top_pct", "cutoff_value"]
    ordered_cols = front + [c for c in result.columns if c not in front]
    return result[ordered_cols]


def make_decile_lift(df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Create a weighted score decile lift table, ranked from highest score to lowest."""
    if n_bins <= 1:
        raise ValueError("n_bins must be > 1")

    ranked = df[["y_true", "score", "sample_weight"]].copy()
    ranked = ranked.sort_values("score", ascending=False).reset_index(drop=True)

    total_weight = float(ranked["sample_weight"].sum())
    total_positive_weight = float((ranked["y_true"] * ranked["sample_weight"]).sum())
    base_rate = safe_divide(total_positive_weight, total_weight)

    ranked["cum_weight"] = ranked["sample_weight"].cumsum()
    ranked["cum_weight_frac"] = ranked["cum_weight"] / total_weight
    ranked["score_decile"] = np.ceil(ranked["cum_weight_frac"] * n_bins).astype(int)
    ranked["score_decile"] = ranked["score_decile"].clip(1, n_bins)

    rows: List[Dict[str, float]] = []
    cumulative_positive_weight = 0.0
    cumulative_population_weight = 0.0

    for decile in range(1, n_bins + 1):
        part = ranked[ranked["score_decile"] == decile]
        population_weight = float(part["sample_weight"].sum())
        positive_weight = float((part["y_true"] * part["sample_weight"]).sum())
        positive_rate = safe_divide(positive_weight, population_weight)
        cumulative_positive_weight += positive_weight
        cumulative_population_weight += population_weight

        rows.append(
            {
                "score_decile": decile,
                "decile_label": f"Top {decile * 10 - 9}-{decile * 10}%" if decile == 1 else f"{decile * 10 - 9}-{decile * 10}%",
                "population_share_weighted": safe_divide(population_weight, total_weight),
                "population_share_pct_weighted": 100.0 * safe_divide(population_weight, total_weight),
                "positive_rate_>50K_weighted": positive_rate,
                "lift_vs_base_rate": safe_divide(positive_rate, base_rate),
                "positive_capture_share_weighted": safe_divide(positive_weight, total_positive_weight),
                "cumulative_population_share_weighted": safe_divide(cumulative_population_weight, total_weight),
                "cumulative_positive_capture_share_weighted": safe_divide(
                    cumulative_positive_weight, total_positive_weight
                ),
                "score_min": float(part["score"].min()) if len(part) else np.nan,
                "score_max": float(part["score"].max()) if len(part) else np.nan,
            }
        )

    return pd.DataFrame(rows)


def save_precision_recall_threshold_plot(threshold_df: pd.DataFrame, outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threshold_df["cutoff_value"], threshold_df["precision_>50K_weighted"], label="Precision >50K")
    ax.plot(threshold_df["cutoff_value"], threshold_df["recall_>50K_weighted"], label="Recall >50K")
    ax.plot(threshold_df["cutoff_value"], threshold_df["f1_>50K_weighted"], label="F1 >50K")
    ax.set_title("Weighted Precision / Recall / F1 by Score Threshold")
    ax.set_xlabel("Score threshold for predicting >50K")
    ax.set_ylabel("Weighted metric")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def save_top_percent_tradeoff_plot(top_pct_df: pd.DataFrame, outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(top_pct_df["requested_top_pct"], top_pct_df["precision_>50K_weighted"], marker="o", label="Precision >50K")
    ax.plot(top_pct_df["requested_top_pct"], top_pct_df["recall_>50K_weighted"], marker="o", label="Recall >50K")
    ax.plot(top_pct_df["requested_top_pct"], top_pct_df["f1_>50K_weighted"], marker="o", label="F1 >50K")
    ax.set_title("Marketing Targeting Trade-off by Top Population Percentage")
    ax.set_xlabel("Target top X% of weighted population by model score")
    ax.set_ylabel("Weighted metric")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def save_lift_chart(decile_df: pd.DataFrame, outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(decile_df["score_decile"], decile_df["lift_vs_base_rate"])
    ax.axhline(1.0, linestyle="--", linewidth=1)
    ax.set_title("Weighted Lift by Model Score Decile")
    ax.set_xlabel("Score decile, ranked high to low")
    ax.set_ylabel("Lift vs. overall >50K base rate")
    ax.set_xticks(decile_df["score_decile"])
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outpath, dpi=160)
    plt.close(fig)


def choose_recommendations(threshold_df: pd.DataFrame, top_pct_df: pd.DataFrame) -> Dict[str, pd.Series]:
    """Pick a few useful rows for the report."""
    valid_thresholds = threshold_df[threshold_df["target_share_weighted"] > 0].copy()

    best_f1 = valid_thresholds.sort_values(
        ["f1_>50K_weighted", "precision_>50K_weighted"], ascending=False
    ).iloc[0]

    default_050 = valid_thresholds.iloc[(valid_thresholds["cutoff_value"] - 0.5).abs().argsort()].iloc[0]

    # A conservative threshold: among thresholds with recall >= 0.50, maximize precision.
    recall_50 = valid_thresholds[valid_thresholds["recall_>50K_weighted"] >= 0.50]
    if len(recall_50):
        conservative = recall_50.sort_values(
            ["precision_>50K_weighted", "f1_>50K_weighted"], ascending=False
        ).iloc[0]
    else:
        conservative = best_f1

    # A broad threshold: among thresholds with recall >= 0.80, maximize precision.
    recall_80 = valid_thresholds[valid_thresholds["recall_>50K_weighted"] >= 0.80]
    if len(recall_80):
        broad = recall_80.sort_values(
            ["precision_>50K_weighted", "f1_>50K_weighted"], ascending=False
        ).iloc[0]
    else:
        broad = best_f1

    # Top 10% is often a useful client-facing marketing example. Fall back to closest available.
    top_10 = top_pct_df.iloc[(top_pct_df["requested_top_pct"] - 10.0).abs().argsort()].iloc[0]

    return {
        "best_f1_threshold": best_f1,
        "default_0_50_threshold": default_050,
        "conservative_threshold_recall_at_least_50pct": conservative,
        "broad_threshold_recall_at_least_80pct": broad,
        "top_10pct_targeting": top_10,
    }


def fmt_pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def fmt_metric(x: float) -> str:
    return f"{x:.4f}"


def save_recommendation_text(
    path: Path,
    model_name: str,
    base_rate: float,
    recommendations: Dict[str, pd.Series],
    predictions_path: Path,
) -> None:
    lines: List[str] = []
    lines.append("Classification Threshold and Marketing Targeting Recommendations")
    lines.append("=" * 68)
    lines.append("")
    lines.append(f"Input predictions: {predictions_path}")
    lines.append(f"Model analyzed: {model_name}")
    lines.append(f"Weighted >50K base rate in the test population: {fmt_pct(base_rate)}")
    lines.append("")
    lines.append("Recommended ways to explain the model to the client:")
    lines.append("")

    best = recommendations["best_f1_threshold"]
    lines.append("1. Balanced model decision threshold")
    lines.append(
        f"   Use threshold {best['cutoff_value']:.2f}. This maximizes weighted F1 in the threshold grid."
    )
    lines.append(
        f"   Target share: {best['target_share_pct_weighted']:.2f}% | "
        f"Precision: {fmt_metric(best['precision_>50K_weighted'])} | "
        f"Recall: {fmt_metric(best['recall_>50K_weighted'])} | "
        f"F1: {fmt_metric(best['f1_>50K_weighted'])} | "
        f"Lift: {fmt_metric(best['lift_vs_base_rate'])}x"
    )
    lines.append("")

    broad = recommendations["broad_threshold_recall_at_least_80pct"]
    lines.append("2. Broad low-cost campaign option")
    lines.append(
        f"   Use threshold {broad['cutoff_value']:.2f} when the client wants to capture at least ~80% "
        "of the high-income group and can tolerate a larger target list."
    )
    lines.append(
        f"   Target share: {broad['target_share_pct_weighted']:.2f}% | "
        f"Precision: {fmt_metric(broad['precision_>50K_weighted'])} | "
        f"Recall: {fmt_metric(broad['recall_>50K_weighted'])} | "
        f"F1: {fmt_metric(broad['f1_>50K_weighted'])} | "
        f"Lift: {fmt_metric(broad['lift_vs_base_rate'])}x"
    )
    lines.append("")

    conservative = recommendations["conservative_threshold_recall_at_least_50pct"]
    lines.append("3. Conservative higher-cost campaign option")
    lines.append(
        f"   Use threshold {conservative['cutoff_value']:.2f} when the client wants a smaller, more precise "
        "target list while still capturing at least ~50% of high-income people."
    )
    lines.append(
        f"   Target share: {conservative['target_share_pct_weighted']:.2f}% | "
        f"Precision: {fmt_metric(conservative['precision_>50K_weighted'])} | "
        f"Recall: {fmt_metric(conservative['recall_>50K_weighted'])} | "
        f"F1: {fmt_metric(conservative['f1_>50K_weighted'])} | "
        f"Lift: {fmt_metric(conservative['lift_vs_base_rate'])}x"
    )
    lines.append("")

    top10 = recommendations["top_10pct_targeting"]
    lines.append("4. Ranking-based recommendation")
    lines.append(
        "   Instead of using a fixed probability threshold, the client can rank people by score and "
        "target the top X% based on campaign budget."
    )
    lines.append(
        f"   Example top 10% targeting | Actual weighted target share: {top10['target_share_pct_weighted']:.2f}% | "
        f"Precision: {fmt_metric(top10['precision_>50K_weighted'])} | "
        f"Recall: {fmt_metric(top10['recall_>50K_weighted'])} | "
        f"Lift: {fmt_metric(top10['lift_vs_base_rate'])}x"
    )
    lines.append("")

    default = recommendations["default_0_50_threshold"]
    lines.append("5. Default 0.50 threshold, for comparison")
    lines.append(
        f"   Target share: {default['target_share_pct_weighted']:.2f}% | "
        f"Precision: {fmt_metric(default['precision_>50K_weighted'])} | "
        f"Recall: {fmt_metric(default['recall_>50K_weighted'])} | "
        f"F1: {fmt_metric(default['f1_>50K_weighted'])} | "
        f"Lift: {fmt_metric(default['lift_vs_base_rate'])}x"
    )
    lines.append("")

    lines.append("Suggested report wording:")
    lines.append(
        "The model is most useful as a ranking model for marketing. The client can choose a "
        "broader or narrower target population depending on campaign cost. For low-cost outreach, "
        "a lower threshold increases high-income recall. For high-cost outreach, a higher threshold "
        "or top-decile targeting improves precision and lift over the population base rate."
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    predictions_path = args.predictions or auto_find_predictions(args.model_name, outdir)
    print(f"Reading predictions from: {predictions_path}")
    df = load_predictions(predictions_path)

    base_rate = weighted_base_rate(df["y_true"], df["sample_weight"])
    print("\n=== Prediction dataset summary ===")
    print(f"Rows: {len(df):,}")
    print(f"Weighted >50K base rate: {base_rate:.4%}")
    print(f"Score range: min={df['score'].min():.6f}, max={df['score'].max():.6f}")

    print("\n=== Creating threshold metrics ===")
    threshold_df = make_threshold_metrics(df, args.threshold_step)
    threshold_path = outdir / "classification_threshold_metrics.csv"
    threshold_df.to_csv(threshold_path, index=False)
    print(f"Saved: {threshold_path}")

    print("\n=== Creating top-percent targeting metrics ===")
    top_pct_df = make_top_percent_metrics(df, args.top_pcts)
    top_pct_path = outdir / "classification_top_percent_metrics.csv"
    top_pct_df.to_csv(top_pct_path, index=False)
    print(f"Saved: {top_pct_path}")

    print("\n=== Creating decile lift table ===")
    decile_df = make_decile_lift(df, n_bins=10)
    decile_path = outdir / "classification_decile_lift.csv"
    decile_df.to_csv(decile_path, index=False)
    print(f"Saved: {decile_path}")

    pr_plot_path = outdir / "classification_precision_recall_by_threshold.png"
    save_precision_recall_threshold_plot(threshold_df, pr_plot_path)
    print(f"Saved: {pr_plot_path}")

    top_pct_plot_path = outdir / "classification_top_percent_tradeoff.png"
    save_top_percent_tradeoff_plot(top_pct_df, top_pct_plot_path)
    print(f"Saved: {top_pct_plot_path}")

    lift_plot_path = outdir / "classification_lift_chart.png"
    save_lift_chart(decile_df, lift_plot_path)
    print(f"Saved: {lift_plot_path}")

    recommendations = choose_recommendations(threshold_df, top_pct_df)
    recommendation_path = outdir / "classification_threshold_recommendations.txt"
    save_recommendation_text(
        path=recommendation_path,
        model_name=args.model_name,
        base_rate=base_rate,
        recommendations=recommendations,
        predictions_path=predictions_path,
    )
    print(f"Saved: {recommendation_path}")

    # Also save a small machine-readable summary for later report generation.
    summary_path = outdir / "classification_threshold_summary.json"
    summary = {
        "model_name": args.model_name,
        "predictions_path": str(predictions_path),
        "weighted_base_rate_>50K": base_rate,
        "recommendations": {
            name: {k: (float(v) if isinstance(v, (int, float, np.number)) else str(v)) for k, v in row.to_dict().items()}
            for name, row in recommendations.items()
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {summary_path}")

    print("\n=== Recommended rows for report ===")
    display_cols = [
        "strategy",
        "cutoff_value",
        "target_share_pct_weighted",
        "precision_>50K_weighted",
        "recall_>50K_weighted",
        "f1_>50K_weighted",
        "lift_vs_base_rate",
    ]
    rec_df = pd.DataFrame([row[display_cols].to_dict() for row in recommendations.values()])
    rec_df.insert(0, "recommendation", list(recommendations.keys()))
    print(rec_df.to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
