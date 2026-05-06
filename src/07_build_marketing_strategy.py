#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Score-based marketing segmentation

Purpose:
    Convert the final CatBoost classifier scores and the unsupervised
    K-Prototypes segments into concrete marketing activation recommendations.

Inputs by default:
    outputs/classification_predictions_catboost_balanced.csv
    outputs/kprototypes_segment_assignments.csv
    census-bureau.data
    census-bureau.columns

Why this script exists:
    The unsupervised segmentation model answers: "What broad customer personas
    exist in the data?"

    The CatBoost score answers: "How likely is this individual to be in the
    >50K income group?"

    Combining them answers the business question: "Which segment-score groups
    should the retail client target first, and with what type of campaign?"

Outputs:
    outputs/marketing_score_band_summary.csv
    outputs/marketing_top_percent_band_summary.csv
    outputs/marketing_segment_score_matrix.csv
    outputs/marketing_segment_priority_recommendations.csv
    outputs/marketing_segment_score_heatmap.png
    outputs/marketing_segment_population_heatmap.png
    outputs/marketing_business_recommendations.txt
    outputs/marketing_run_config.json

Run after CatBoost and K-Prototypes:
    python src/07_build_marketing_strategy.py

If you only want score-band strategy and do not have K-Prototypes assignments:
    python src/07_build_marketing_strategy.py --no-segments
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TARGET_COL = "label"
WEIGHT_COL = "weight"
YEAR_COL = "year"
ORIGINAL_ROW_ID_COL = "original_row_id"
SEGMENT_COL = "segment"
POSITIVE_CLASS_NAME = ">50K"
NEGATIVE_CLASS_NAME = "<=50K"
SCORE_COL = "score_or_probability_>50K"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine CatBoost scores with K-Prototypes segments for marketing targeting recommendations."
    )
    parser.add_argument("--data", type=Path, default=None, help="Path to census-bureau.data")
    parser.add_argument("--columns", type=Path, default=None, help="Path to census-bureau.columns")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("outputs/classification_predictions_catboost_balanced.csv"),
        help="Prediction CSV from CatBoost classifier",
    )
    parser.add_argument(
        "--segments",
        type=Path,
        default=Path("outputs/kprototypes_segment_assignments.csv"),
        help="K-Prototypes assignment CSV",
    )
    parser.add_argument("--no-segments", action="store_true", help="Run score-band analysis without segment assignments")
    parser.add_argument("--outdir", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--prediction-year", type=int, default=95, help="Year corresponding to prediction rows. Default: 95")
    parser.add_argument("--balanced-threshold", type=float, default=0.35, help="Recommended balanced CatBoost threshold")
    parser.add_argument("--conservative-threshold", type=float, default=0.50, help="Recommended conservative CatBoost threshold")
    parser.add_argument("--broad-threshold", type=float, default=0.14, help="Broad low-cost campaign threshold")
    parser.add_argument("--min-cell-share-pct", type=float, default=0.25, help="Minimum weighted population share for priority table")
    parser.add_argument("--top-n-recommendations", type=int, default=20, help="Rows saved in priority recommendation table")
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
    raise FileNotFoundError(f"Could not find {filename}; pass it explicitly with --data or --columns")


def read_column_names(columns_path: Path) -> List[str]:
    cols = [line.strip() for line in columns_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cols:
        raise ValueError(f"No columns found in {columns_path}")
    return cols


def normalize_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
        df[col] = df[col].replace({"?": np.nan, "": np.nan})
    return df


def normalize_income_label(value: object) -> Optional[int]:
    if pd.isna(value):
        return None
    text = str(value).strip().replace(".", "")
    if text in {"50000+", "+50000", ">50000", ">50K", "50K+"}:
        return 1
    if text in {"- 50000", "-50000", "50000-", "<=50000", "<50000", "<=50K", "<50K"}:
        return 0
    if "50000+" in text or ">50" in text:
        return 1
    if "50000" in text:
        return 0
    raise ValueError(f"Unexpected income label: {value!r}")


def load_raw_dataset(data_path: Path, columns_path: Path) -> pd.DataFrame:
    cols = read_column_names(columns_path)
    df = pd.read_csv(data_path, header=None, names=cols, na_values=[], keep_default_na=False)
    df[ORIGINAL_ROW_ID_COL] = np.arange(len(df), dtype=int)
    df = normalize_object_columns(df)
    df["income_gt50k"] = df[TARGET_COL].map(normalize_income_label).astype("Int64")
    df[TARGET_COL] = df["income_gt50k"].map({0: NEGATIVE_CLASS_NAME, 1: POSITIVE_CLASS_NAME})
    df[WEIGHT_COL] = pd.to_numeric(df[WEIGHT_COL], errors="coerce")
    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
    df = df.dropna(subset=[TARGET_COL, "income_gt50k", WEIGHT_COL, YEAR_COL]).copy()
    return df


def find_score_column(predictions: pd.DataFrame) -> str:
    candidates = [
        SCORE_COL,
        "predicted_probability_>50K",
        "probability_>50K",
        "score",
        "y_score",
    ]
    for col in candidates:
        if col in predictions.columns:
            return col
    numeric_cols = predictions.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if "score" in col.lower() or "prob" in col.lower():
            return col
    raise ValueError(
        f"Could not find score column in predictions. Expected one of {candidates}. "
        f"Available columns: {list(predictions.columns)}"
    )


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    w = pd.to_numeric(weights, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not mask.any():
        return float("nan")
    return float(np.average(v[mask], weights=w[mask]))


def add_prediction_scores_by_position(test_df: pd.DataFrame, predictions: pd.DataFrame, score_col: str) -> pd.DataFrame:
    if len(test_df) != len(predictions):
        raise ValueError(
            f"Prediction rows ({len(predictions):,}) do not match year-holdout rows ({len(test_df):,}). "
            "Use the same split that produced the prediction file, or add original row IDs to the prediction file."
        )
    result = test_df.reset_index(drop=True).copy()
    pred = predictions.reset_index(drop=True).copy()
    result["catboost_score"] = pd.to_numeric(pred[score_col], errors="coerce")
    if "y_true" in pred.columns:
        pred_y = pd.to_numeric(pred["y_true"], errors="coerce").astype("Int64")
        mismatch = int((pred_y != result["income_gt50k"].astype("Int64")).fillna(False).sum())
        if mismatch > 0:
            print(f"WARNING: {mismatch:,} y_true values in predictions differ from raw test labels.")
    if "y_pred" in pred.columns:
        result["catboost_pred_default"] = pd.to_numeric(pred["y_pred"], errors="coerce")
    return result


def attach_segments(scored_df: pd.DataFrame, segments_path: Path) -> pd.DataFrame:
    if not segments_path.exists():
        raise FileNotFoundError(
            f"Segment assignment file not found: {segments_path}. Run 10_train_kprototypes_segmentation.py first or pass --no-segments."
        )
    seg = pd.read_csv(segments_path)
    required = {ORIGINAL_ROW_ID_COL, SEGMENT_COL}
    missing = required - set(seg.columns)
    if missing:
        raise ValueError(f"Segment assignment file is missing columns: {missing}")
    keep_cols = [ORIGINAL_ROW_ID_COL, SEGMENT_COL]
    if "raw_cluster" in seg.columns:
        keep_cols.append("raw_cluster")
    merged = scored_df.merge(seg[keep_cols], on=ORIGINAL_ROW_ID_COL, how="left", validate="one_to_one")
    missing_segments = int(merged[SEGMENT_COL].isna().sum())
    if missing_segments > 0:
        print(f"WARNING: {missing_segments:,} scored rows did not find a K-Prototypes segment.")
    return merged


def assign_threshold_band(score: float, conservative: float, balanced: float, broad: float) -> str:
    if pd.isna(score):
        return "Missing score"
    if score >= conservative:
        return "A. Conservative / premium target"
    if score >= balanced:
        return "B. Balanced target"
    if score >= broad:
        return "C. Broad low-cost target"
    return "D. Low priority"


def assign_score_bands(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    result = df.copy()
    result["threshold_score_band"] = result["catboost_score"].map(
        lambda s: assign_threshold_band(s, args.conservative_threshold, args.balanced_threshold, args.broad_threshold)
    )

    # Weighted top-percent bands. These are exclusive buckets by descending score.
    result = result.sort_values("catboost_score", ascending=False).reset_index(drop=True)
    total_weight = float(result[WEIGHT_COL].sum())
    result["weighted_rank_pct"] = 100.0 * result[WEIGHT_COL].cumsum() / total_weight if total_weight > 0 else np.nan
    bins = [-np.inf, 5.0, 10.0, 20.0, 100.0, np.inf]
    labels = ["Top 5%", "Next 5%", "Next 10%", "Bottom 80%", "Outside ranked population"]
    result["top_percent_band"] = pd.cut(result["weighted_rank_pct"], bins=bins, labels=labels, right=True).astype(str)
    return result


def summarize_group(df: pd.DataFrame, group_cols: List[str], base_rate: float) -> pd.DataFrame:
    total_weight = float(df[WEIGHT_COL].sum())
    total_positive_weight = float((df[WEIGHT_COL] * df["income_gt50k"].astype(float)).sum())
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        w_sum = float(g[WEIGHT_COL].sum())
        pos_weight = float((g[WEIGHT_COL] * g["income_gt50k"].astype(float)).sum())
        rate = pos_weight / w_sum if w_sum > 0 else np.nan
        row = {col: key for col, key in zip(group_cols, keys)}
        row.update(
            {
                "unweighted_count": int(len(g)),
                "weighted_population": w_sum,
                "weighted_population_share_pct": 100.0 * w_sum / total_weight if total_weight > 0 else np.nan,
                "weighted_>50K_count": pos_weight,
                "weighted_>50K_rate_pct": 100.0 * rate if pd.notna(rate) else np.nan,
                "recall_contribution_pct": 100.0 * pos_weight / total_positive_weight if total_positive_weight > 0 else np.nan,
                "lift_vs_base_rate": rate / base_rate if base_rate > 0 and pd.notna(rate) else np.nan,
                "weighted_avg_catboost_score": weighted_mean(g["catboost_score"], g[WEIGHT_COL]),
                "min_score": float(g["catboost_score"].min()),
                "max_score": float(g["catboost_score"].max()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def add_recommended_action(row: pd.Series) -> str:
    band = str(row.get("threshold_score_band", ""))
    precision = row.get("weighted_>50K_rate_pct", np.nan)
    lift = row.get("lift_vs_base_rate", np.nan)
    share = row.get("weighted_population_share_pct", np.nan)
    if band.startswith("A"):
        return "Premium offer / high-cost direct outreach"
    if band.startswith("B"):
        return "Primary high-income campaign target"
    if band.startswith("C"):
        return "Low-cost digital campaign or audience expansion"
    if pd.notna(precision) and precision >= 50 and pd.notna(lift) and lift >= 7 and pd.notna(share) and share >= 0.5:
        return "Selective test campaign"
    return "Deprioritize for high-income campaign"


def build_priority_recommendations(matrix: pd.DataFrame, min_cell_share_pct: float, top_n: int) -> pd.DataFrame:
    if matrix.empty:
        return matrix
    rec = matrix.copy()
    rec = rec[rec["weighted_population_share_pct"] >= min_cell_share_pct].copy()
    if rec.empty:
        rec = matrix.copy()
    rec["expected_value_score"] = (
        rec["weighted_population_share_pct"].clip(lower=0)
        * rec["weighted_>50K_rate_pct"].clip(lower=0)
        * np.log1p(rec["lift_vs_base_rate"].clip(lower=0))
    )
    rec["recommended_action"] = rec.apply(add_recommended_action, axis=1)
    rec = rec.sort_values(
        ["expected_value_score", "weighted_>50K_rate_pct", "recall_contribution_pct"],
        ascending=[False, False, False],
    )
    return rec.head(top_n).reset_index(drop=True)


def plot_heatmap(
    matrix: pd.DataFrame,
    value_col: str,
    title: str,
    outpath: Path,
) -> None:
    if matrix.empty or SEGMENT_COL not in matrix.columns:
        return
    pivot = matrix.pivot_table(
        index=SEGMENT_COL,
        columns="threshold_score_band",
        values=value_col,
        aggfunc="mean",
    ).sort_index()
    if pivot.empty:
        return
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.6 * len(pivot.index))))
    im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("CatBoost score band")
    ax.set_ylabel("K-Prototypes segment")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def write_business_recommendations(
    outpath: Path,
    scored_df: pd.DataFrame,
    score_band_summary: pd.DataFrame,
    top_percent_summary: pd.DataFrame,
    priority: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    base_rate = weighted_mean(scored_df["income_gt50k"], scored_df[WEIGHT_COL])
    lines: List[str] = []
    lines.append("Score-Based Marketing Segment Recommendations")
    lines.append("=" * 52)
    lines.append("")
    lines.append(f"Holdout population rows: {len(scored_df):,}")
    lines.append(f"Weighted >50K base rate: {100.0 * base_rate:.2f}%")
    lines.append(
        f"Threshold bands: conservative >= {args.conservative_threshold:.2f}, "
        f"balanced >= {args.balanced_threshold:.2f}, broad >= {args.broad_threshold:.2f}."
    )
    lines.append("")

    lines.append("Threshold-band strategy:")
    for _, row in score_band_summary.sort_values("threshold_score_band").iterrows():
        lines.append(
            f"- {row['threshold_score_band']}: {row['weighted_population_share_pct']:.2f}% of weighted population, "
            f">50K rate {row['weighted_>50K_rate_pct']:.2f}%, "
            f"recall contribution {row['recall_contribution_pct']:.2f}%, "
            f"lift {row['lift_vs_base_rate']:.2f}x."
        )
    lines.append("")

    lines.append("Top-percent strategy:")
    for _, row in top_percent_summary.sort_values("top_percent_band").iterrows():
        lines.append(
            f"- {row['top_percent_band']}: {row['weighted_population_share_pct']:.2f}% of weighted population, "
            f">50K rate {row['weighted_>50K_rate_pct']:.2f}%, "
            f"recall contribution {row['recall_contribution_pct']:.2f}%, "
            f"lift {row['lift_vs_base_rate']:.2f}x."
        )
    lines.append("")

    if not priority.empty and SEGMENT_COL in priority.columns:
        lines.append("Highest-priority segment-score cells:")
        for _, row in priority.head(10).iterrows():
            lines.append(
                f"- Segment {int(row[SEGMENT_COL])}, {row['threshold_score_band']}: "
                f"{row['weighted_population_share_pct']:.2f}% population, "
                f">50K rate {row['weighted_>50K_rate_pct']:.2f}%, "
                f"recall contribution {row['recall_contribution_pct']:.2f}%, "
                f"lift {row['lift_vs_base_rate']:.2f}x. "
                f"Action: {row['recommended_action']}."
            )
        lines.append("")

    lines.append("Recommended usage:")
    lines.append("- Use conservative score band for high-cost campaigns such as direct mail, premium offers, or sales-assisted outreach.")
    lines.append("- Use balanced score band as the primary high-income marketing audience.")
    lines.append("- Use broad score band only for low-cost digital channels where false positives are acceptable.")
    lines.append("- Use K-Prototypes segment overlays to tailor creative messaging and channel strategy by persona.")
    lines.append("- For fixed-budget campaigns, use top-percent targeting rather than a fixed threshold.")
    outpath.write_text("\n".join(lines), encoding="utf-8")


def save_run_config(args: argparse.Namespace, outdir: Path, metadata: Dict[str, object]) -> None:
    payload = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "metadata": metadata}
    (outdir / "marketing_run_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    data_path = args.data or auto_find_file("census-bureau.data")
    columns_path = args.columns or auto_find_file("census-bureau.columns")

    print(f"Reading data from:        {data_path}")
    print(f"Reading columns from:     {columns_path}")
    print(f"Reading predictions from: {args.predictions}")

    raw_df = load_raw_dataset(data_path, columns_path)
    predictions = pd.read_csv(args.predictions)
    score_col = find_score_column(predictions)

    test_df = raw_df[raw_df[YEAR_COL] == args.prediction_year].copy()
    scored_df = add_prediction_scores_by_position(test_df, predictions, score_col)

    if not args.no_segments:
        print(f"Reading segments from:    {args.segments}")
        scored_df = attach_segments(scored_df, args.segments)
    else:
        scored_df[SEGMENT_COL] = "All"

    scored_df = assign_score_bands(scored_df, args)
    base_rate = weighted_mean(scored_df["income_gt50k"], scored_df[WEIGHT_COL])

    print("\n=== Scored holdout summary ===")
    print(f"Rows: {len(scored_df):,}")
    print(f"Weighted >50K base rate: {100.0 * base_rate:.4f}%")
    print(f"Score range: min={scored_df['catboost_score'].min():.6f}, max={scored_df['catboost_score'].max():.6f}")

    score_band_summary = summarize_group(scored_df, ["threshold_score_band"], base_rate)
    top_percent_summary = summarize_group(scored_df, ["top_percent_band"], base_rate)

    score_band_path = outdir / "marketing_score_band_summary.csv"
    top_percent_path = outdir / "marketing_top_percent_band_summary.csv"
    score_band_summary.to_csv(score_band_path, index=False)
    top_percent_summary.to_csv(top_percent_path, index=False)
    print(f"Saved score-band summary: {score_band_path}")
    print(f"Saved top-percent summary: {top_percent_path}")

    if SEGMENT_COL in scored_df.columns and not args.no_segments:
        matrix = summarize_group(scored_df, [SEGMENT_COL, "threshold_score_band"], base_rate)
        matrix_path = outdir / "marketing_segment_score_matrix.csv"
        matrix.to_csv(matrix_path, index=False)
        print(f"Saved segment-score matrix: {matrix_path}")

        priority = build_priority_recommendations(matrix, args.min_cell_share_pct, args.top_n_recommendations)
        priority_path = outdir / "marketing_segment_priority_recommendations.csv"
        priority.to_csv(priority_path, index=False)
        print(f"Saved priority recommendations: {priority_path}")

        plot_heatmap(
            matrix,
            "weighted_>50K_rate_pct",
            "Segment x CatBoost Score Band\nWeighted >50K Rate (%)",
            outdir / "marketing_segment_score_heatmap.png",
        )
        plot_heatmap(
            matrix,
            "weighted_population_share_pct",
            "Segment x CatBoost Score Band\nWeighted Population Share (%)",
            outdir / "marketing_segment_population_heatmap.png",
        )
        print("Saved segment-score heatmaps: outputs/marketing_segment_*_heatmap.png")
    else:
        matrix = pd.DataFrame()
        priority = pd.DataFrame()

    scored_sample_path = outdir / "marketing_scored_holdout_sample.csv"
    keep_cols = [
        ORIGINAL_ROW_ID_COL,
        YEAR_COL,
        TARGET_COL,
        "income_gt50k",
        WEIGHT_COL,
        "catboost_score",
        "threshold_score_band",
        "top_percent_band",
    ]
    if SEGMENT_COL in scored_df.columns:
        keep_cols.insert(5, SEGMENT_COL)
    scored_df[keep_cols].head(10000).to_csv(scored_sample_path, index=False)
    print(f"Saved scored holdout sample: {scored_sample_path}")

    recommendations_path = outdir / "marketing_business_recommendations.txt"
    write_business_recommendations(
        recommendations_path,
        scored_df,
        score_band_summary,
        top_percent_summary,
        priority,
        args,
    )
    print(f"Saved business recommendations: {recommendations_path}")

    save_run_config(
        args,
        outdir,
        metadata={
            "n_scored_rows": int(len(scored_df)),
            "prediction_year": int(args.prediction_year),
            "score_column_used": score_col,
            "weighted_base_rate": float(base_rate),
            "prediction_path": str(args.predictions),
            "segments_path": str(args.segments) if not args.no_segments else None,
            "data_path": str(data_path),
            "columns_path": str(columns_path),
        },
    )
    print(f"Saved run config: {outdir / 'marketing_run_config.json'}")

    print("\n=== Threshold-band summary for report ===")
    display_cols = [
        "threshold_score_band",
        "weighted_population_share_pct",
        "weighted_>50K_rate_pct",
        "recall_contribution_pct",
        "lift_vs_base_rate",
    ]
    print(score_band_summary[display_cols].sort_values("threshold_score_band").to_string(index=False))

    if not priority.empty and SEGMENT_COL in priority.columns:
        print("\n=== Top segment-score recommendations for report ===")
        display_cols = [
            SEGMENT_COL,
            "threshold_score_band",
            "weighted_population_share_pct",
            "weighted_>50K_rate_pct",
            "recall_contribution_pct",
            "lift_vs_base_rate",
            "recommended_action",
        ]
        print(priority[display_cols].head(10).to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
