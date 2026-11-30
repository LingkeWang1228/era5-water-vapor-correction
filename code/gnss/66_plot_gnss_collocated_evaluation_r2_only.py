#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate the JAG-style GNSS-collocated evaluation table and three figures.

Only RMSE, MAE, MBE, and R² are retained in the summary table.
Correlation is intentionally excluded.

The script creates three separate publication-ready figures:
1. Pairwise RMSE
2. Pairwise MAE
3. Pairwise R²

Example
-------
python 66_plot_gnss_collocated_evaluation_r2_only.py ^
  --metrics primary98_final_product_metrics.csv ^
  --pairs primary98_final_product_metrics_by_pair.csv ^
  --min-pair-n 30 ^
  --output-dir gnss_collocated_results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


PRODUCT_LABELS = {
    "ML": "Model-corrected IWV",
    "Nearby_RS": "Nearby radiosonde IWV",
}


def create_summary_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Create the publication summary table without correlation."""
    groups = [
        ("overall", "ALL", "Overall"),
        ("season", "winter", "Cold season"),
        ("season", "summer", "Warm season"),
        ("pair_class", "CORE", "CORE pairs"),
        ("pair_class", "EXTENDED", "EXTENDED pairs"),
    ]

    rows = []

    for scope, group, label in groups:
        sub = metrics[
            (metrics["scope"] == scope)
            & (metrics["group"] == group)
            & (metrics["product"].isin(PRODUCT_LABELS))
        ].copy()

        if len(sub) != 2:
            print(
                f"Warning: skipped {scope}/{group}; "
                f"expected two products but found {len(sub)}."
            )
            continue

        nearby = sub[sub["product"] == "Nearby_RS"].iloc[0]
        corrected = sub[sub["product"] == "ML"].iloc[0]

        rmse_reduction = (
            (nearby["rmse_mm"] - corrected["rmse_mm"])
            / nearby["rmse_mm"]
            * 100.0
        )
        mae_reduction = (
            (nearby["mae_mm"] - corrected["mae_mm"])
            / nearby["mae_mm"]
            * 100.0
        )

        for product in ("ML", "Nearby_RS"):
            row = sub[sub["product"] == product].iloc[0]

            rows.append(
                {
                    "Evaluation subset": label,
                    "Product": PRODUCT_LABELS[product],
                    "N": int(row["n"]),
                    "RMSE (mm)": round(float(row["rmse_mm"]), 3),
                    "MAE (mm)": round(float(row["mae_mm"]), 3),
                    "MBE (mm)": round(float(row["mbe_mm"]), 3),
                    "R²": round(float(row["r2"]), 3),
                    "RMSE reduction (%)": (
                        round(rmse_reduction, 1)
                        if product == "ML"
                        else np.nan
                    ),
                    "MAE reduction (%)": (
                        round(mae_reduction, 1)
                        if product == "ML"
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)


def prepare_pair_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Place model-corrected and nearby-radiosonde metrics side by side."""
    selected = pairs[
        pairs["product"].isin(PRODUCT_LABELS)
    ].copy()

    index_columns = [
        "radiosonde_source",
        "radiosonde",
        "gnss",
        "group",
    ]

    wide = selected.pivot_table(
        index=index_columns,
        columns="product",
        values=[
            "n",
            "rmse_mm",
            "mae_mm",
            "mbe_mm",
            "r2",
        ],
        aggfunc="first",
    )

    wide.columns = [
        f"{metric}_{product}"
        for metric, product in wide.columns
    ]

    return wide.reset_index()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8.0,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.linewidth": 0.70,
            "xtick.major.width": 0.60,
            "ytick.major.width": 0.60,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_base.with_suffix(".png"),
        dpi=500,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    fig.savefig(
        output_base.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.03,
    )
    fig.savefig(
        output_base.with_suffix(".tif"),
        dpi=500,
        bbox_inches="tight",
        pad_inches=0.03,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def plot_single_metric(
    data: pd.DataFrame,
    metric: str,
    title: str,
    x_label: str,
    y_label: str,
    better_direction: str,
    output_base: Path,
) -> None:
    """
    Produce one standalone pairwise comparison figure.

    For RMSE and MAE, values below the 1:1 line are better.
    For R², values above the 1:1 line are better.
    """
    x_name = f"{metric}_Nearby_RS"
    y_name = f"{metric}_ML"

    finite = (
        np.isfinite(data[x_name])
        & np.isfinite(data[y_name])
    )
    plot_data = data.loc[finite].copy()

    if plot_data.empty:
        raise ValueError(f"No finite pairwise values found for {metric}.")

    x_all = plot_data[x_name].to_numpy(dtype=float)
    y_all = plot_data[y_name].to_numpy(dtype=float)

    lower = min(np.min(x_all), np.min(y_all))
    upper = max(np.max(x_all), np.max(y_all))
    span = upper - lower if upper > lower else 1.0

    lower -= 0.04 * span
    upper += 0.04 * span

    if better_direction == "lower":
        better_count = int(
            (plot_data[y_name] < plot_data[x_name]).sum()
        )
        better_text = "lower"
    elif better_direction == "higher":
        better_count = int(
            (plot_data[y_name] > plot_data[x_name]).sum()
        )
        better_text = "higher"
    else:
        raise ValueError(
            "better_direction must be 'lower' or 'higher'."
        )

    configure_style()

    # Elsevier/JAG single-column-compatible square figure.
    fig, ax = plt.subplots(figsize=(3.55, 3.35))

    marker_by_group = {
        "CORE": "o",
        "EXTENDED": "^",
    }

    for group in ("CORE", "EXTENDED"):
        subset = plot_data[plot_data["group"] == group]

        if subset.empty:
            continue

        ax.scatter(
            subset[x_name],
            subset[y_name],
            marker=marker_by_group[group],
            s=27 if group == "CORE" else 38,
            alpha=0.75,
            linewidths=0.55,
            label=f"{group} (n={len(subset)})",
        )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        linewidth=0.95,
        label="1:1 line",
    )

    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_aspect("equal", adjustable="box")

    ax.set_title(title, pad=5)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

    ax.grid(
        True,
        linewidth=0.35,
        alpha=0.35,
    )

    total = len(plot_data)
    ax.text(
        0.04,
        0.96,
        f"{better_count}/{total} pairs {better_text}\n"
        f"({100.0 * better_count / total:.1f}%)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        bbox={
            "boxstyle": "round,pad=0.25",
            "alpha": 0.78,
        },
    )

    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    ax.legend(
        loc="lower right",
        frameon=True,
        fontsize=6.8,
        handletextpad=0.4,
    )

    fig.tight_layout(pad=0.6)
    save_figure(fig, output_base)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create GNSS-collocated evaluation outputs "
            "without the correlation metric."
        )
    )

    parser.add_argument(
        "--metrics",
        required=True,
        type=Path,
        help="Aggregate product-metric CSV.",
    )
    parser.add_argument(
        "--pairs",
        required=True,
        type=Path,
        help="Station-pair metric CSV.",
    )
    parser.add_argument(
        "--min-pair-n",
        type=int,
        default=30,
        help=(
            "Minimum number of common observations required for a "
            "station pair to be included in the pairwise figures. "
            "Default: 30"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("gnss_collocated_results"),
        help="Output directory.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.metrics.exists():
        raise FileNotFoundError(args.metrics)
    if not args.pairs.exists():
        raise FileNotFoundError(args.pairs)

    metrics = pd.read_csv(args.metrics)
    pairs = pd.read_csv(args.pairs)

    summary = create_summary_table(metrics)
    wide = prepare_pair_table(pairs)

    figure_data = wide[
        (wide["n_ML"] >= args.min_pair_n)
        & (wide["n_Nearby_RS"] >= args.min_pair_n)
    ].copy()

    if figure_data.empty:
        raise ValueError(
            f"No station pairs satisfy N >= {args.min_pair_n}."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = (
        args.output_dir
        / "table_gnss_collocated_evaluation_r2_only.csv"
    )
    pair_path = (
        args.output_dir
        / "station_pair_metrics_r2_only.csv"
    )

    summary.to_csv(summary_path, index=False)
    wide.to_csv(pair_path, index=False)

    plot_single_metric(
        data=figure_data,
        metric="rmse_mm",
        title="Pairwise RMSE comparison",
        x_label="Nearby radiosonde RMSE (mm)",
        y_label="Model-corrected RMSE (mm)",
        better_direction="lower",
        output_base=(
            args.output_dir
            / "figure_pairwise_rmse_jag"
        ),
    )

    plot_single_metric(
        data=figure_data,
        metric="mae_mm",
        title="Pairwise MAE comparison",
        x_label="Nearby radiosonde MAE (mm)",
        y_label="Model-corrected MAE (mm)",
        better_direction="lower",
        output_base=(
            args.output_dir
            / "figure_pairwise_mae_jag"
        ),
    )

    plot_single_metric(
        data=figure_data,
        metric="r2",
        title="Pairwise R² comparison",
        x_label="Nearby radiosonde R²",
        y_label="Model-corrected R²",
        better_direction="higher",
        output_base=(
            args.output_dir
            / "figure_pairwise_r2_jag"
        ),
    )

    print(f"Valid pairs in metric file: {len(wide)}")
    print(
        f"Pairs included in figures "
        f"(N >= {args.min_pair_n}): {len(figure_data)}"
    )
    print(f"Summary table: {summary_path}")
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
