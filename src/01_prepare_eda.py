"""
Prepare a Tableau-ready EDA dataset 
This script is to create human-readable fields and weighted helper measures for exploratory analysis and
business reporting.

Expected input files in --data-dir:
  - census-bureau.columns
  - census-bureau.data

Main output:
  - outputs/eda/eda_tableau_ready.csv

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "outputs" / "eda"

COLUMNS_FILENAME = "census-bureau.columns"
DATA_FILENAME = "census-bureau.data"

UNKNOWN_CATEGORY = "Unknown / Not applicable"

MIGRATION_COLUMNS = [
    "region of previous residence",
    "state of previous residence",
    "migration code-change in msa",
    "migration code-change in reg",
    "migration code-move within reg",
    "live in this house 1 year ago",
    "migration prev res in sunbelt",
]

BIRTH_COUNTRY_COLUMNS = [
    "country of birth father",
    "country of birth mother",
    "country of birth self",
]

LOW_MISSING_CATEGORICAL_COLUMNS = [
    "hispanic origin",
]

DISPLAY_FILL_COLUMNS = MIGRATION_COLUMNS + BIRTH_COUNTRY_COLUMNS + LOW_MISSING_CATEGORICAL_COLUMNS


# -----------------------------------------------------------------------------
# Loading utilities
# -----------------------------------------------------------------------------


def load_column_names(columns_path: Path) -> list[str]:
    """Load column names from the separate header file."""
    with open(columns_path, "r", encoding="utf-8") as f:
        columns = [line.strip() for line in f if line.strip()]

    if not columns:
        raise ValueError(f"No columns found in {columns_path}")

    return columns


def strip_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove leading/trailing whitespace from string columns."""
    object_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        df[col] = df[col].str.strip()
    return df


def load_raw_data(data_dir: Path) -> pd.DataFrame:
    """Load raw Census data using the provided column-name file."""
    columns_path = data_dir / COLUMNS_FILENAME
    data_path = data_dir / DATA_FILENAME

    if not columns_path.exists():
        raise FileNotFoundError(f"Missing columns file: {columns_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Missing data file: {data_path}")

    columns = load_column_names(columns_path)

    df = pd.read_csv(
        data_path,
        names=columns,
        sep=",",
        skipinitialspace=True,
        na_values=["?"],
        keep_default_na=False,
        low_memory=False,
    )
    df = strip_object_columns(df)

    return df


# -----------------------------------------------------------------------------
# Feature engineering for EDA / Tableau
# -----------------------------------------------------------------------------


def require_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def add_income_and_weight_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add target and weight helper fields for Tableau aggregation."""
    require_columns(df, ["label", "weight"])

    df["income_gt_50k"] = df["label"].str.contains(r"50000\+", regex=True, na=False).astype(int)
    df["income_group"] = np.where(df["income_gt_50k"].eq(1), ">50K", "<=50K")

    # Tableau-friendly helper measures.
    df["record_count"] = 1
    df["population_weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df["weighted_income_flag"] = df["population_weight"] * df["income_gt_50k"]
    df["weighted_high_income_count"] = df["weighted_income_flag"]
    df["weighted_low_income_count"] = df["population_weight"] * (1 - df["income_gt_50k"])

    return df


def add_core_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Create coarse bins that are easier to use in business-facing charts."""
    require_columns(df, ["age", "weeks worked in year"])

    df["age_bin"] = pd.cut(
        pd.to_numeric(df["age"], errors="coerce"),
        bins=[0, 17, 24, 34, 44, 54, 64, 200],
        labels=["0-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
        include_lowest=True,
    )

    df["weeks_worked_bin"] = pd.cut(
        pd.to_numeric(df["weeks worked in year"], errors="coerce"),
        bins=[-1, 0, 13, 26, 39, 51, 52],
        labels=["0", "1-13", "14-26", "27-39", "40-51", "52"],
        include_lowest=True,
    )

    return df


def add_zero_positive_bin(
    df: pd.DataFrame,
    source_col: str,
    output_col: str,
    positive_bins: list[float],
    positive_labels: list[str],
) -> pd.DataFrame:
    """Bin skewed nonnegative numeric variables with many zeros."""
    if source_col not in df.columns:
        return df

    values = pd.to_numeric(df[source_col], errors="coerce")

    result = pd.Series(index=df.index, dtype="object")
    result[values.eq(0)] = "0"
    result[values.isna()] = UNKNOWN_CATEGORY

    positive_mask = values.gt(0)
    result.loc[positive_mask] = pd.cut(
        values.loc[positive_mask],
        bins=positive_bins,
        labels=positive_labels,
        include_lowest=True,
    ).astype("object")

    df[output_col] = result.fillna(UNKNOWN_CATEGORY)
    return df


def add_financial_indicator_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add chart-friendly bins and flags for highly skewed financial fields."""
    for col in ["capital gains", "capital losses", "dividends from stocks", "wage per hour"]:
        if col in df.columns:
            numeric_col = pd.to_numeric(df[col], errors="coerce")
            clean_name = col.replace(" ", "_")
            df[f"has_{clean_name}"] = numeric_col.gt(0).astype(int)

    df = add_zero_positive_bin(
        df,
        source_col="capital gains",
        output_col="capital_gains_bin",
        positive_bins=[0, 999, 9999, np.inf],
        positive_labels=["1-999", "1K-9,999", "10K+"],
    )

    df = add_zero_positive_bin(
        df,
        source_col="capital losses",
        output_col="capital_losses_bin",
        positive_bins=[0, 999, 2999, np.inf],
        positive_labels=["1-999", "1K-2,999", "3K+"],
    )

    df = add_zero_positive_bin(
        df,
        source_col="dividends from stocks",
        output_col="stock_dividends_bin",
        positive_bins=[0, 99, 999, 9999, np.inf],
        positive_labels=["1-99", "100-999", "1K-9,999", "10K+"],
    )

    df = add_zero_positive_bin(
        df,
        source_col="wage per hour",
        output_col="wage_per_hour_bin",
        positive_bins=[0, 999, 1999, 3999, np.inf],
        positive_labels=["1-999", "1K-1,999", "2K-3,999", "4K+"],
    )

    return df


def add_missing_display_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep original columns, but add display versions for columns where missingness
    is analytically meaningful for Tableau.
    """
    for col in DISPLAY_FILL_COLUMNS:
        if col in df.columns:
            df[f"{col} display"] = df[col].fillna(UNKNOWN_CATEGORY)
            df[f"{col} missing_flag"] = df[col].isna().astype(int)

    return df


def add_migration_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add simplified migration fields for business-facing EDA."""
    col = "live in this house 1 year ago"
    if col not in df.columns:
        return df

    live = df[col].fillna(UNKNOWN_CATEGORY)

    df["recent_mover_group"] = np.select(
        [
            live.eq("No"),
            live.eq("Yes"),
            live.str.contains("Not in universe", case=False, na=False),
        ],
        [
            "Moved within last year",
            "Same house 1 year ago",
            "Not applicable / under 1 year old",
        ],
        default=UNKNOWN_CATEGORY,
    )

    df["is_recent_mover"] = live.eq("No").astype(int)
    if "population_weight" in df.columns:
        df["weighted_recent_mover_count"] = df["population_weight"] * df["is_recent_mover"]

    return df


def add_citizenship_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a simplified citizenship / birthplace grouping for EDA."""
    if "citizenship" not in df.columns:
        return df

    citizenship = df["citizenship"].fillna(UNKNOWN_CATEGORY)

    df["citizenship_group"] = np.select(
        [
            citizenship.str.contains("Native", case=False, na=False),
            citizenship.str.contains("Foreign born- U S citizen", case=False, na=False),
            citizenship.str.contains("Foreign born- Not a citizen", case=False, na=False),
        ],
        [
            "Native-born U.S. citizen",
            "Foreign-born U.S. citizen",
            "Foreign-born non-citizen",
        ],
        default=UNKNOWN_CATEGORY,
    )

    df["is_foreign_born"] = citizenship.str.contains("Foreign born", case=False, na=False).astype(int)

    return df


def prepare_tableau_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all EDA-oriented transformations."""
    df = df.copy()
    df = add_income_and_weight_features(df)
    df = add_core_bins(df)
    df = add_financial_indicator_features(df)
    df = add_missing_display_features(df)
    df = add_migration_features(df)
    df = add_citizenship_features(df)
    return df


# -----------------------------------------------------------------------------
# Summary outputs
# -----------------------------------------------------------------------------


def build_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        pd.DataFrame(
            {
                "column": df.columns,
                "null_count": df.isna().sum().values,
                "null_pct": (df.isna().mean().values * 100).round(2),
            }
        )
        .sort_values(["null_pct", "null_count"], ascending=False)
        .reset_index(drop=True)
    )


def build_target_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("income_group", dropna=False)
        .agg(
            row_count=("record_count", "sum"),
            weighted_count=("population_weight", "sum"),
            weighted_high_income_count=("weighted_income_flag", "sum"),
        )
        .reset_index()
    )

    summary["row_pct"] = (summary["row_count"] / summary["row_count"].sum() * 100).round(2)
    summary["weighted_pct"] = (
        summary["weighted_count"] / summary["weighted_count"].sum() * 100
    ).round(2)
    return summary


def build_added_fields_dictionary() -> pd.DataFrame:
    rows = [
        ("income_gt_50k", "Binary target: 1 if label is >50K, else 0."),
        ("income_group", "Human-readable target group: <=50K or >50K."),
        ("record_count", "Constant 1; useful for COUNT-like row aggregation in Tableau."),
        ("population_weight", "Numeric copy of the Census weight field."),
        (
            "weighted_income_flag",
            "population_weight * income_gt_50k; use SUM(weighted_income_flag) / SUM(population_weight) for weighted >50K rate.",
        ),
        ("weighted_high_income_count", "Alias of weighted_income_flag for readability."),
        ("weighted_low_income_count", "population_weight * (1 - income_gt_50k)."),
        ("age_bin", "Coarse age group for visualization."),
        ("weeks_worked_bin", "Coarse annual weeks-worked group for visualization."),
        ("capital_gains_bin", "Zero/positive bins for capital gains."),
        ("capital_losses_bin", "Zero/positive bins for capital losses."),
        ("stock_dividends_bin", "Zero/positive bins for dividends from stocks."),
        ("wage_per_hour_bin", "Zero/positive bins for wage per hour."),
        ("recent_mover_group", "Simplified interpretation of live in this house 1 year ago."),
        ("is_recent_mover", "1 if respondent moved within the last year, else 0."),
        ("weighted_recent_mover_count", "population_weight * is_recent_mover."),
        ("citizenship_group", "Simplified native-born / foreign-born grouping."),
        ("is_foreign_born", "1 if citizenship indicates foreign-born, else 0."),
        (
            "<source column> display",
            "Display-safe copy of selected columns where missing values are filled as Unknown / Not applicable.",
        ),
        ("<source column> missing_flag", "1 if selected source column was missing, else 0."),
    ]
    return pd.DataFrame(rows, columns=["field", "description"])


def write_outputs(df: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "tableau_ready": output_dir / "eda_tableau_ready.csv",
        "target_summary": output_dir / "eda_target_summary.csv",
        "missing_summary": output_dir / "eda_missing_summary.csv",
        "field_dictionary": output_dir / "eda_added_fields_dictionary.csv",
    }

    df.to_csv(paths["tableau_ready"], index=False)
    build_target_summary(df).to_csv(paths["target_summary"], index=False)
    build_missing_summary(df).to_csv(paths["missing_summary"], index=False)
    build_added_fields_dictionary().to_csv(paths["field_dictionary"], index=False)

    return paths


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a Tableau-ready EDA CSV for the Census income take-home project."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing census-bureau.columns and census-bureau.data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where EDA outputs will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw_df = load_raw_data(args.data_dir)
    eda_df = prepare_tableau_dataset(raw_df)
    paths = write_outputs(eda_df, args.output_dir)

    target_summary = build_target_summary(eda_df)
    missing_summary = build_missing_summary(eda_df)

    print("Tableau EDA preparation completed.")
    print(f"Data directory: {args.data_dir.resolve()}")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(f"Rows: {eda_df.shape[0]:,}")
    print(f"Columns: {eda_df.shape[1]:,}")
    print("\nSaved files:")
    for name, path in paths.items():
        print(f"  {name}: {path}")

    print("\nTarget summary:")
    print(target_summary.to_string(index=False))

    print("\nTop columns by missing percentage:")
    print(missing_summary.head(10).to_string(index=False))

    print("\nRecommended Tableau calculations:")
    print("  Weighted population size = SUM([population_weight])")
    print("  Weighted >50K count      = SUM([weighted_income_flag])")
    print("  Weighted >50K rate       = SUM([weighted_income_flag]) / SUM([population_weight])")
    print("  Unweighted >50K rate     = AVG([income_gt_50k])")

    print("\nRecommended first Tableau views:")
    print("  1. Weighted >50K rate by age_bin")
    print("  2. Weighted >50K rate by education")
    print("  3. Weighted >50K rate by weeks_worked_bin")
    print("  4. Weighted >50K rate by major occupation code")
    print("  5. Weighted >50K rate by recent_mover_group")


if __name__ == "__main__":
    main()
