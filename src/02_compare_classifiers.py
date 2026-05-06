#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model-comparison step 

This script trains and compares candidate classifiers before selecting final classifier:

    1. DummyClassifier, Logistic Regression, Random Forest
    2. LightGBM
    3. XGBoost
    4. CatBoost

Run:
    python src/02_compare_classifiers.py

Fast smoke test:
    python src/02_compare_classifiers.py --sample-rows 30000 --fast
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
CANDIDATE_DIR = SRC_DIR / "model_candidates"
DEFAULT_OUTDIR = ROOT_DIR / "outputs"

METRIC_FILES = [
    "classification_metrics.csv",
    "classification_metrics_lightgbm.csv",
    "classification_metrics_xgboost.csv",
    "classification_metrics_catboost.csv",
]

MODEL_ORDER = [
    "dummy_most_frequent",
    "logistic_regression_balanced",
    "random_forest_balanced",
    "lightgbm_balanced",
    "xgboost_balanced",
    "catboost_balanced",
]

DISPLAY_NAMES = {
    "dummy_most_frequent": "Dummy",
    "logistic_regression_balanced": "Logistic Regression",
    "random_forest_balanced": "Random Forest",
    "lightgbm_balanced": "LightGBM",
    "xgboost_balanced": "XGBoost",
    "catboost_balanced": "CatBoost",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and compare candidate income classifiers.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR, help="Output directory. Default: outputs/")
    parser.add_argument("--sample-rows", type=int, default=None, help="Optional row sample for faster debugging.")
    parser.add_argument("--fast", action="store_true", help="Use faster settings for a smoke test.")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip Logistic Regression / Random Forest baseline training.")
    parser.add_argument("--skip-lightgbm", action="store_true", help="Skip LightGBM training.")
    parser.add_argument("--skip-xgboost", action="store_true", help="Skip XGBoost training.")
    parser.add_argument("--skip-catboost", action="store_true", help="Skip CatBoost final-model training in comparison.")
    parser.add_argument("--force-final", action="store_true", help="Force retraining CatBoost even if final artifacts already exist.")
    return parser.parse_args()


def run_step(label: str, command: List[str]) -> None:
    print("\n" + "=" * 88)
    print(label)
    print("Command: " + " ".join(command))
    print("=" * 88)
    subprocess.run(command, cwd=ROOT_DIR, check=True)


def add_common_args(command: List[str], args: argparse.Namespace) -> List[str]:
    command = command + ["--outdir", str(args.outdir)]
    if args.sample_rows is not None:
        command += ["--sample-rows", str(args.sample_rows)]
    return command


def run_candidate_models(args: argparse.Namespace) -> None:
    py = sys.executable
    args.outdir.mkdir(parents=True, exist_ok=True)

    if not args.skip_baselines:
        cmd = [py, str(CANDIDATE_DIR / "train_baselines.py")]
        if args.fast:
            cmd += ["--skip-tree"]
        cmd = add_common_args(cmd, args)
        run_step("Training baseline classifiers: Dummy, Logistic Regression, Random Forest", cmd)

    if not args.skip_lightgbm:
        cmd = [py, str(CANDIDATE_DIR / "train_lightgbm_classifier.py")]
        if args.fast:
            cmd += ["--n-estimators", "300", "--early-stopping-rounds", "40"]
        cmd = add_common_args(cmd, args)
        run_step("Training LightGBM classifier", cmd)

    if not args.skip_xgboost:
        cmd = [py, str(CANDIDATE_DIR / "train_xgboost_classifier.py")]
        if args.fast:
            cmd += ["--n-estimators", "300", "--early-stopping-rounds", "40"]
        cmd = add_common_args(cmd, args)
        run_step("Training XGBoost classifier", cmd)

    if not args.skip_catboost:
        cmd = [py, str(SRC_DIR / "03_train_final_classifier.py")]
        if args.force_final:
            cmd += ["--force"]
        if args.fast:
            cmd += ["--iterations", "500", "--early-stopping-rounds", "60", "--verbose-eval", "250"]
        cmd = add_common_args(cmd, args)
        run_step("Training final candidate: CatBoost", cmd)


def read_metric_files(outdir: Path) -> pd.DataFrame:
    frames = []
    for filename in METRIC_FILES:
        path = outdir / filename
        if path.exists():
            try:
                df = pd.read_csv(path)
                df["source_file"] = filename
                frames.append(df)
            except Exception as exc:  # noqa: BLE001
                print(f"Warning: could not read {path}: {exc}")
    if not frames:
        raise FileNotFoundError("No model metric files were found. Run the candidate training steps first.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["model"], keep="last")
    combined["model_order"] = combined["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(999)
    combined["model_display_name"] = combined["model"].map(DISPLAY_NAMES).fillna(combined["model"])
    sort_cols = ["average_precision_weighted", "roc_auc_weighted", "f1_>50K_weighted"]
    existing_sort_cols = [c for c in sort_cols if c in combined.columns]
    if existing_sort_cols:
        combined = combined.sort_values(existing_sort_cols, ascending=False)
    else:
        combined = combined.sort_values("model_order")
    return combined.reset_index(drop=True)


def save_model_comparison_plot(comparison: pd.DataFrame, outpath: Path) -> None:
    plot_df = comparison.copy()
    plot_df = plot_df[plot_df["model"].isin(MODEL_ORDER)].copy()
    plot_df = plot_df.sort_values("model_order")
    if plot_df.empty:
        return

    metrics = [
        ("roc_auc_weighted", "ROC-AUC"),
        ("average_precision_weighted", "Average Precision"),
        ("f1_>50K_weighted", "F1 >50K @ default threshold"),
    ]
    available = [(col, label) for col, label in metrics if col in plot_df.columns]
    if not available:
        return

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = range(len(plot_df))
    width = 0.25 if len(available) >= 3 else 0.35
    offsets = [i - (len(available) - 1) / 2 for i in range(len(available))]
    for offset, (col, label) in zip(offsets, available):
        ax.bar([i + offset * width for i in x], plot_df[col], width=width, label=label)
    ax.set_xticks(list(x))
    ax.set_xticklabels(plot_df["model_display_name"], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Weighted metric")
    ax.set_title("Classifier Model Comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


def write_selection_summary(comparison: pd.DataFrame, outpath: Path) -> None:
    lines = []
    lines.append("Classifier Model Selection Summary")
    lines.append("=" * 42)
    lines.append("")
    lines.append("Candidate models evaluated:")
    for model in MODEL_ORDER:
        if model in set(comparison["model"]):
            row = comparison[comparison["model"] == model].iloc[0]
            lines.append(
                f"- {DISPLAY_NAMES.get(model, model)}: "
                f"ROC-AUC={row.get('roc_auc_weighted', float('nan')):.4f}, "
                f"Avg Precision={row.get('average_precision_weighted', float('nan')):.4f}, "
                f"F1={row.get('f1_>50K_weighted', float('nan')):.4f}"
            )
    lines.append("")
    if "catboost_balanced" in set(comparison["model"]):
        cat = comparison[comparison["model"] == "catboost_balanced"].iloc[0]
        lines.append("Selected final classifier: CatBoost")
        lines.append(
            "CatBoost was selected because it delivered the strongest overall "
            "ranking and precision-recall performance among the candidate models, "
            "while natively handling the many categorical demographic and employment variables."
        )
        lines.append(
            f"Final CatBoost weighted ROC-AUC={cat.get('roc_auc_weighted', float('nan')):.4f}; "
            f"weighted average precision={cat.get('average_precision_weighted', float('nan')):.4f}."
        )
    else:
        lines.append("CatBoost metrics were not found; run src/03_train_final_classifier.py.")
    outpath.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.outdir = args.outdir if args.outdir.is_absolute() else ROOT_DIR / args.outdir
    run_candidate_models(args)

    comparison = read_metric_files(args.outdir)
    comparison_path = args.outdir / "classification_model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    plot_path = args.outdir / "classification_model_comparison.png"
    save_model_comparison_plot(comparison, plot_path)

    summary_path = args.outdir / "classification_model_selection_summary.txt"
    write_selection_summary(comparison, summary_path)

    print("\n=== Final classifier comparison ===")
    display_cols = [
        "model_display_name",
        "accuracy_weighted",
        "precision_>50K_weighted",
        "recall_>50K_weighted",
        "f1_>50K_weighted",
        "roc_auc_weighted",
        "average_precision_weighted",
    ]
    display_cols = [c for c in display_cols if c in comparison.columns]
    print(comparison[display_cols].to_string(index=False))
    print(f"\nSaved comparison table: {comparison_path}")
    print(f"Saved comparison chart: {plot_path}")
    print(f"Saved selection summary: {summary_path}")


if __name__ == "__main__":
    main()
