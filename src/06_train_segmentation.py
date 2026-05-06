#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

K-Prototypes segmentation pipeline 

Purpose:
    Add a mixed-data clustering model that is better matched to this dataset than
    plain KMeans over one-hot encoded data.

Why K-Prototypes here:
    - The Census dataset contains mixed numeric and categorical variables.
    - Most features are categorical demographic / employment variables.
    - K-Prototypes combines numeric distance with categorical matching distance,
      so it can cluster mixed data directly.

Important modeling choices:
    1. The income label is NOT used to create clusters. It is used only after
       clustering to profile each segment's >50K rate.
    2. The Census `weight` column is NOT used as a clustering feature. It is used
       for weighted segment profiling.
    3. The year column is excluded by default because it is a collection-period
       variable rather than a stable person-level attribute.
    4. Numeric features are median-imputed and standardized before K-Prototypes,
       while categorical features are kept as category strings.

Outputs:
    outputs/kprototypes_model_comparison.csv
    outputs/kprototypes_segment_summary.csv
    outputs/kprototypes_numeric_profile.csv
    outputs/kprototypes_top_categorical_drivers.csv
    outputs/kprototypes_segment_assignments.csv
    outputs/kprototypes_segment_assignments_sample.csv
    outputs/kprototypes_population_share.png
    outputs/kprototypes_income_rate_by_segment.png
    outputs/kprototypes_numeric_heatmap.png
    outputs/kprototypes_business_summary.txt
    outputs/kprototypes_model.pkl
    outputs/kprototypes_run_config.json


Run:
    python src/06_train_segmentation.py

Fast smoke test:
    python src/06_train_segmentation.py --sample-rows 30000 --k 5 --max-iter 10 --n-init 1

Optional k comparison:
    python src/06_train_segmentation.py --compare-k --k-min 3 --k-max 8
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from kmodes.kprototypes import KPrototypes
except ImportError:  # handled in main()
    KPrototypes = None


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
ORIGINAL_ROW_ID_COL = "original_row_id"
SEGMENT_COL = "segment"
POSITIVE_CLASS_NAME = ">50K"
NEGATIVE_CLASS_NAME = "<=50K"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and profile K-Prototypes customer segments for the Census take-home project."
    )
    parser.add_argument("--data", type=Path, default=None, help="Path to census-bureau.data")
    parser.add_argument("--columns", type=Path, default=None, help="Path to census-bureau.columns")
    parser.add_argument("--outdir", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--k", type=int, default=5, help="Final number of segments. Default: 5")
    parser.add_argument("--compare-k", action="store_true", help="Fit k-min..k-max candidates before final model")
    parser.add_argument("--k-min", type=int, default=3, help="Minimum k for --compare-k. Default: 3")
    parser.add_argument("--k-max", type=int, default=8, help="Maximum k for --compare-k. Default: 8")
    parser.add_argument("--max-iter", type=int, default=20, help="K-Prototypes max iterations. Default: 20")
    parser.add_argument("--n-init", type=int, default=2, help="K-Prototypes n_init. Default: 2")
    parser.add_argument("--init", choices=["Cao", "Huang", "random"], default="Cao", help="K-Prototypes init")
    parser.add_argument("--gamma", type=float, default=None, help="Optional categorical/numeric tradeoff gamma")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--sample-rows", type=int, default=None, help="Optional random sample for debugging")
    parser.add_argument("--include-year-feature", action="store_true", help="Include year as clustering feature")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel jobs used by kmodes. Default: 1")
    parser.add_argument("--verbose", type=int, default=0, help="K-Prototypes verbosity. Default: 0")
    parser.add_argument("--top-drivers-per-segment", type=int, default=20, help="Top categorical drivers to save per segment")
    parser.add_argument("--min-driver-segment-share", type=float, default=0.05, help="Minimum segment share for categorical driver rows")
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


def load_dataset(data_path: Path, columns_path: Path, sample_rows: Optional[int], random_state: int) -> pd.DataFrame:
    cols = read_column_names(columns_path)
    df = pd.read_csv(data_path, header=None, names=cols, na_values=[], keep_default_na=False)
    df[ORIGINAL_ROW_ID_COL] = np.arange(len(df), dtype=int)
    df = normalize_object_columns(df)

    df["income_gt50k"] = df[TARGET_COL].map(normalize_income_label).astype("Int64")
    df[TARGET_COL] = df["income_gt50k"].map({0: NEGATIVE_CLASS_NAME, 1: POSITIVE_CLASS_NAME})

    df[WEIGHT_COL] = pd.to_numeric(df[WEIGHT_COL], errors="coerce")
    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=[TARGET_COL, "income_gt50k", WEIGHT_COL, YEAR_COL]).copy()
    after = len(df)
    if after < before:
        print(f"Dropped {before - after:,} rows with missing target/weight/year.")

    if sample_rows is not None and sample_rows < len(df):
        df = df.sample(n=sample_rows, random_state=random_state).copy()
        print(f"Using sampled dataset for debugging: {len(df):,} rows")

    return df


def make_feature_lists(df: pd.DataFrame, include_year_feature: bool) -> Tuple[List[str], List[str], List[str]]:
    exclude = {TARGET_COL, "income_gt50k", WEIGHT_COL, ORIGINAL_ROW_ID_COL}
    if not include_year_feature:
        exclude.add(YEAR_COL)
    features = [c for c in df.columns if c not in exclude]
    numeric_features = [c for c in NUMERIC_FEATURES if c in features]
    categorical_features = [c for c in features if c not in numeric_features]
    return features, numeric_features, categorical_features


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    w = pd.to_numeric(weights, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not mask.any():
        return float("nan")
    return float(np.average(v[mask], weights=w[mask]))


def weighted_share(mask: pd.Series, weights: pd.Series) -> float:
    w = pd.to_numeric(weights, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    m = mask.fillna(False).to_numpy(dtype=bool)
    total = float(w.sum())
    if total <= 0:
        return float("nan")
    return float(w[m].sum() / total)


def prepare_kprototypes_matrix(
    df: pd.DataFrame,
    numeric_features: List[str],
    categorical_features: List[str],
) -> Tuple[np.ndarray, List[int], Dict[str, Dict[str, float]]]:
    """Return object matrix with standardized numeric columns followed by categorical strings."""
    metadata: Dict[str, Dict[str, float]] = {}
    numeric_arrays: List[np.ndarray] = []

    for col in numeric_features:
        s = pd.to_numeric(df[col], errors="coerce")
        median = float(s.median()) if s.notna().any() else 0.0
        filled = s.fillna(median).astype(float)
        mean = float(filled.mean())
        std = float(filled.std(ddof=0))
        if not np.isfinite(std) or std == 0.0:
            std = 1.0
        scaled = ((filled - mean) / std).to_numpy(dtype=float)
        numeric_arrays.append(scaled)
        metadata[col] = {"median": median, "mean": mean, "std": std}

    if numeric_arrays:
        numeric_matrix = np.column_stack(numeric_arrays)
    else:
        numeric_matrix = np.empty((len(df), 0), dtype=float)

    categorical_matrix = []
    for col in categorical_features:
        categorical_matrix.append(df[col].astype("string").fillna("Unknown").astype(str).to_numpy(dtype=object))
    if categorical_matrix:
        cat_matrix = np.column_stack(categorical_matrix)
    else:
        cat_matrix = np.empty((len(df), 0), dtype=object)

    X = np.column_stack([numeric_matrix.astype(object), cat_matrix])
    categorical_indices = list(range(len(numeric_features), len(numeric_features) + len(categorical_features)))
    return X, categorical_indices, metadata


def fit_kprototypes(
    X: np.ndarray,
    categorical_indices: List[int],
    k: int,
    args: argparse.Namespace,
) -> Tuple[object, np.ndarray]:
    if KPrototypes is None:
        raise ImportError(
            "kmodes is not installed. Install it with: python -m pip install kmodes"
        )
    model = KPrototypes(
        n_clusters=k,
        init=args.init,
        n_init=args.n_init,
        max_iter=args.max_iter,
        gamma=args.gamma,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        verbose=args.verbose,
    )
    labels = model.fit_predict(X, categorical=categorical_indices)
    return model, labels


def relabel_by_income_rate(df: pd.DataFrame, raw_label_col: str = "raw_cluster") -> Dict[int, int]:
    rows = []
    for cluster, g in df.groupby(raw_label_col):
        rate = weighted_mean(g["income_gt50k"], g[WEIGHT_COL])
        rows.append((int(cluster), rate))
    rows = sorted(rows, key=lambda x: (-x[1], x[0]))
    return {old: i + 1 for i, (old, _) in enumerate(rows)}


def build_segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    total_weight = float(df[WEIGHT_COL].sum())
    base_rate = weighted_mean(df["income_gt50k"], df[WEIGHT_COL])
    records = []
    for segment, g in df.groupby(SEGMENT_COL, sort=True):
        w_sum = float(g[WEIGHT_COL].sum())
        rate = weighted_mean(g["income_gt50k"], g[WEIGHT_COL])
        record = {
            SEGMENT_COL: int(segment),
            "unweighted_count": int(len(g)),
            "weighted_population": w_sum,
            "weighted_population_share_pct": 100.0 * w_sum / total_weight if total_weight > 0 else np.nan,
            "weighted_>50K_rate_pct": 100.0 * rate,
            "income_lift_vs_base_rate": rate / base_rate if base_rate > 0 else np.nan,
        }
        for col in ["age", "weeks worked in year", "wage per hour", "capital gains", "dividends from stocks"]:
            if col in g.columns:
                record[f"weighted_mean_{safe_name(col)}"] = weighted_mean(g[col], g[WEIGHT_COL])
        records.append(record)
    return pd.DataFrame(records).sort_values(SEGMENT_COL).reset_index(drop=True)


def build_numeric_profile(df: pd.DataFrame, numeric_features: List[str]) -> pd.DataFrame:
    rows = []
    for col in numeric_features:
        overall = weighted_mean(df[col], df[WEIGHT_COL])
        unweighted_std = float(pd.to_numeric(df[col], errors="coerce").std(ddof=0))
        if not np.isfinite(unweighted_std) or unweighted_std == 0.0:
            unweighted_std = np.nan
        for segment, g in df.groupby(SEGMENT_COL, sort=True):
            mean = weighted_mean(g[col], g[WEIGHT_COL])
            rows.append(
                {
                    SEGMENT_COL: int(segment),
                    "feature": col,
                    "weighted_mean": mean,
                    "overall_weighted_mean": overall,
                    "difference_from_overall": mean - overall,
                    "standardized_difference": (mean - overall) / unweighted_std if np.isfinite(unweighted_std) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def build_top_categorical_drivers(
    df: pd.DataFrame,
    categorical_features: List[str],
    top_n_per_segment: int,
    min_segment_share: float,
) -> pd.DataFrame:
    rows = []
    total_weight = float(df[WEIGHT_COL].sum())
    for col in categorical_features:
        overall = (
            df.groupby(col, dropna=False)[WEIGHT_COL]
            .sum()
            .div(total_weight)
            .rename("overall_share")
        )
        for segment, g in df.groupby(SEGMENT_COL, sort=True):
            seg_weight = float(g[WEIGHT_COL].sum())
            if seg_weight <= 0:
                continue
            seg_shares = g.groupby(col, dropna=False)[WEIGHT_COL].sum().div(seg_weight)
            for category, seg_share in seg_shares.items():
                overall_share = float(overall.get(category, 0.0))
                if seg_share < min_segment_share:
                    continue
                lift = float(seg_share / overall_share) if overall_share > 0 else np.nan
                rows.append(
                    {
                        SEGMENT_COL: int(segment),
                        "feature": col,
                        "category": str(category),
                        "segment_share_pct": 100.0 * float(seg_share),
                        "overall_share_pct": 100.0 * overall_share,
                        "lift_vs_overall": lift,
                        "difference_pct_points": 100.0 * (float(seg_share) - overall_share),
                    }
                )
    drivers = pd.DataFrame(rows)
    if drivers.empty:
        return drivers
    drivers["driver_score"] = drivers["difference_pct_points"].clip(lower=0) * np.log1p(
        drivers["lift_vs_overall"].replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower=0)
    )
    drivers = drivers.sort_values([SEGMENT_COL, "driver_score", "segment_share_pct"], ascending=[True, False, False])
    return drivers.groupby(SEGMENT_COL, group_keys=False).head(top_n_per_segment).reset_index(drop=True)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()


def plot_bar(df: pd.DataFrame, x_col: str, y_col: str, title: str, ylabel: str, outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(df[x_col].astype(str), df[y_col])
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def plot_numeric_heatmap(numeric_profile: pd.DataFrame, outpath: Path) -> None:
    if numeric_profile.empty:
        return
    pivot = numeric_profile.pivot(index=SEGMENT_COL, columns="feature", values="standardized_difference")
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(pivot.columns)), 4.8))
    im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto")
    ax.set_title("K-Prototypes Segment Numeric Profile\nStandardized Difference from Overall Mean")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Segment")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def plot_model_comparison(comparison: pd.DataFrame, outpath: Path) -> None:
    if comparison.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(comparison["k"], comparison["cost"], marker="o")
    ax.set_title("K-Prototypes Cost by Number of Segments")
    ax.set_xlabel("k")
    ax.set_ylabel("K-Prototypes cost")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def write_business_summary(
    outpath: Path,
    summary: pd.DataFrame,
    drivers: pd.DataFrame,
    numeric_profile: pd.DataFrame,
    base_rate: float,
) -> None:
    lines: List[str] = []
    lines.append("K-Prototypes Segmentation Business Summary")
    lines.append("=" * 48)
    lines.append("")
    lines.append(f"Overall weighted >50K base rate: {100.0 * base_rate:.2f}%")
    lines.append("")
    lines.append("Segment overview:")
    for _, row in summary.sort_values(SEGMENT_COL).iterrows():
        seg = int(row[SEGMENT_COL])
        lines.append(
            f"- Segment {seg}: {row['weighted_population_share_pct']:.2f}% of weighted population, "
            f">50K rate {row['weighted_>50K_rate_pct']:.2f}%, "
            f"income lift {row['income_lift_vs_base_rate']:.2f}x."
        )
        if not drivers.empty:
            top = drivers[drivers[SEGMENT_COL] == seg].head(6)
            if not top.empty:
                driver_text = "; ".join(
                    f"{r['feature']}={r['category']} ({r['segment_share_pct']:.1f}%, lift {r['lift_vs_overall']:.1f}x)"
                    for _, r in top.iterrows()
                )
                lines.append(f"  Defining categorical drivers: {driver_text}")
        if not numeric_profile.empty:
            top_num = numeric_profile[numeric_profile[SEGMENT_COL] == seg].copy()
            top_num["abs_std_diff"] = top_num["standardized_difference"].abs()
            top_num = top_num.sort_values("abs_std_diff", ascending=False).head(3)
            if not top_num.empty:
                num_text = "; ".join(
                    f"{r['feature']} {'above' if r['difference_from_overall'] >= 0 else 'below'} overall"
                    f" ({r['difference_from_overall']:.2f})"
                    for _, r in top_num.iterrows()
                )
                lines.append(f"  Numeric profile: {num_text}")
    lines.append("")
    lines.append("How to use these segments:")
    lines.append("- Use higher-lift segments for premium or high-income-oriented campaigns.")
    lines.append("- Use larger low-lift segments for broad, low-cost awareness campaigns only.")
    lines.append("- Combine these unsupervised personas with CatBoost score bands in 11_score_based_marketing_segments.py for activation priorities.")
    outpath.write_text("\n".join(lines), encoding="utf-8")


def save_run_config(args: argparse.Namespace, outdir: Path, metadata: Dict[str, object]) -> None:
    payload = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "metadata": metadata}
    (outdir / "kprototypes_run_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if KPrototypes is None:
        print("ERROR: kmodes is not installed.", file=sys.stderr)
        print("Install it with: python -m pip install kmodes", file=sys.stderr)
        sys.exit(1)

    data_path = args.data or auto_find_file("census-bureau.data")
    columns_path = args.columns or auto_find_file("census-bureau.columns")
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Reading data from:    {data_path}")
    print(f"Reading columns from: {columns_path}")

    df = load_dataset(data_path, columns_path, args.sample_rows, args.random_state)
    features, numeric_features, categorical_features = make_feature_lists(df, args.include_year_feature)

    print("\n=== Dataset summary ===")
    print(f"Rows: {len(df):,}")
    print(f"Weighted >50K base rate: {100.0 * weighted_mean(df['income_gt50k'], df[WEIGHT_COL]):.4f}%")

    print("\n=== Feature setup ===")
    print(f"Total K-Prototypes features: {len(features)}")
    print(f"Numeric features: {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")
    excluded = [TARGET_COL, "income_gt50k", WEIGHT_COL, ORIGINAL_ROW_ID_COL]
    if not args.include_year_feature:
        excluded.append(YEAR_COL)
    print(f"Excluded from clustering: {', '.join(excluded)}")

    print("\n=== Preparing mixed-data matrix ===")
    X, categorical_indices, preprocessing_metadata = prepare_kprototypes_matrix(df, numeric_features, categorical_features)
    print(f"K-Prototypes matrix shape: {X.shape}")
    print(f"Categorical column indices start at: {categorical_indices[0] if categorical_indices else 'none'}")

    comparison_rows = []
    if args.compare_k:
        print("\n=== Comparing candidate k values ===")
        for k in range(args.k_min, args.k_max + 1):
            print(f"Fitting K-Prototypes k={k} ...")
            model_k, _ = fit_kprototypes(X, categorical_indices, k, args)
            comparison_rows.append({"k": k, "cost": float(model_k.cost_), "n_iter": int(getattr(model_k, "n_iter_", -1))})
        comparison = pd.DataFrame(comparison_rows)
    else:
        comparison = pd.DataFrame(columns=["k", "cost", "n_iter"])

    print("\n=== Final K-Prototypes segmentation model ===")
    print(f"Selected k: {args.k}")
    model, raw_labels = fit_kprototypes(X, categorical_indices, args.k, args)
    if comparison.empty:
        comparison = pd.DataFrame([{"k": args.k, "cost": float(model.cost_), "n_iter": int(getattr(model, "n_iter_", -1))}])
    comparison_path = outdir / "kprototypes_model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print(f"Saved model comparison: {comparison_path}")
    plot_model_comparison(comparison, outdir / "kprototypes_model_comparison.png")

    df = df.copy()
    df["raw_cluster"] = raw_labels.astype(int)
    mapping = relabel_by_income_rate(df, "raw_cluster")
    df[SEGMENT_COL] = df["raw_cluster"].map(mapping).astype(int)
    print(f"Segment relabeling by >50K rate, old_cluster -> segment: {mapping}")

    summary = build_segment_summary(df)
    numeric_profile = build_numeric_profile(df, numeric_features)
    drivers = build_top_categorical_drivers(
        df,
        categorical_features,
        top_n_per_segment=args.top_drivers_per_segment,
        min_segment_share=args.min_driver_segment_share,
    )

    summary_path = outdir / "kprototypes_segment_summary.csv"
    numeric_path = outdir / "kprototypes_numeric_profile.csv"
    drivers_path = outdir / "kprototypes_top_categorical_drivers.csv"
    summary.to_csv(summary_path, index=False)
    numeric_profile.to_csv(numeric_path, index=False)
    drivers.to_csv(drivers_path, index=False)
    print(f"Saved segment summary: {summary_path}")
    print(f"Saved numeric profile: {numeric_path}")
    print(f"Saved top categorical drivers: {drivers_path}")

    assignments_cols = [ORIGINAL_ROW_ID_COL, YEAR_COL, TARGET_COL, "income_gt50k", WEIGHT_COL, "raw_cluster", SEGMENT_COL]
    assignments = df[assignments_cols].copy()
    assignments_path = outdir / "kprototypes_segment_assignments.csv"
    assignments.to_csv(assignments_path, index=False)
    sample_assignments_path = outdir / "kprototypes_segment_assignments_sample.csv"
    assignments.head(5000).to_csv(sample_assignments_path, index=False)
    print(f"Saved full segment assignments: {assignments_path}")
    print(f"Saved sample assignments: {sample_assignments_path}")

    plot_bar(
        summary,
        SEGMENT_COL,
        "weighted_population_share_pct",
        "K-Prototypes Segment Population Share",
        "Weighted population share (%)",
        outdir / "kprototypes_population_share.png",
    )
    plot_bar(
        summary,
        SEGMENT_COL,
        "weighted_>50K_rate_pct",
        "K-Prototypes >50K Rate by Segment",
        "Weighted >50K rate (%)",
        outdir / "kprototypes_income_rate_by_segment.png",
    )
    plot_numeric_heatmap(numeric_profile, outdir / "kprototypes_numeric_heatmap.png")
    print("Saved charts with prefix: outputs/kprototypes_*.png")

    business_summary_path = outdir / "kprototypes_business_summary.txt"
    write_business_summary(business_summary_path, summary, drivers, numeric_profile, weighted_mean(df["income_gt50k"], df[WEIGHT_COL]))
    print(f"Saved business summary: {business_summary_path}")

    model_path = outdir / "kprototypes_model.pkl"
    with model_path.open("wb") as f:
        pickle.dump(
            {
                "model": model,
                "numeric_features": numeric_features,
                "categorical_features": categorical_features,
                "categorical_indices": categorical_indices,
                "segment_mapping": mapping,
                "preprocessing_metadata": preprocessing_metadata,
                "args": vars(args),
            },
            f,
        )
    print(f"Saved model object: {model_path}")

    save_run_config(
        args,
        outdir,
        metadata={
            "n_rows": int(len(df)),
            "n_features": int(len(features)),
            "n_numeric_features": int(len(numeric_features)),
            "n_categorical_features": int(len(categorical_features)),
            "selected_k": int(args.k),
            "final_cost": float(model.cost_),
            "segment_mapping": {str(k): int(v) for k, v in mapping.items()},
            "data_path": str(data_path),
            "columns_path": str(columns_path),
        },
    )
    print(f"Saved run config: {outdir / 'kprototypes_run_config.json'}")

    print("\n=== Segment summary for report ===")
    display_cols = [SEGMENT_COL, "weighted_population_share_pct", "weighted_>50K_rate_pct", "income_lift_vs_base_rate"]
    print(summary[display_cols].to_string(index=False))
    print("\nDone.")


if __name__ == "__main__":
    main()
