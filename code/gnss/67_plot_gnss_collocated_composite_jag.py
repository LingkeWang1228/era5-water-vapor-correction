#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create a 2 x 2 JAG-style composite figure for the spatially collocated
GNSS evaluation.

Panels
------
(a) Pairwise RMSE
(b) Pairwise MAE
(c) Pairwise R²
(d) Percentage of station pairs improved for Overall, CORE, and EXTENDED groups

Example
-------
python 67_plot_gnss_collocated_composite_jag.py ^
  --pairs primary98_final_product_metrics_by_pair.csv ^
  --min-pair-n 30 ^
  --output gnss_collocated_results/figure_gnss_collocated_composite_jag
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


def prepare_pair_data(path: Path, min_pair_n: int) -> pd.DataFrame:
    pairs = pd.read_csv(path)

    selected = pairs[
        pairs["product"].isin(["ML", "Nearby_RS"])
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
    wide = wide.reset_index()

    data = wide[
        (wide["n_ML"] >= min_pair_n)
        & (wide["n_Nearby_RS"] >= min_pair_n)
    ].copy()

    if data.empty:
        raise ValueError(
            f"No station pairs satisfy N >= {min_pair_n}."
        )

    data["RMSE"] = (
        data["rmse_mm_Nearby_RS"]
        - data["rmse_mm_ML"]
    )
    data["MAE"] = (
        data["mae_mm_Nearby_RS"]
        - data["mae_mm_ML"]
    )
    data["R²"] = (
        data["r2_ML"]
        - data["r2_Nearby_RS"]
    )

    return data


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


def improvement_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for group_name in ("Overall", "CORE", "EXTENDED"):
        subset = (
            data
            if group_name == "Overall"
            else data[data["group"] == group_name]
        )

        for metric in ("RMSE", "MAE", "R²"):
            rows.append(
                {
                    "Group": group_name,
                    "Metric": metric,
                    "Improved (%)":
                        100.0 * (subset[metric] > 0).mean(),
                    "N": len(subset),
                }
            )

    return pd.DataFrame(rows)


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


def plot_composite(data: pd.DataFrame, output_base: Path) -> None:
    configure_style()

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.48, 5.9),
    )
    axes = axes.ravel()

    specifications = [
        (
            "rmse_mm",
            "(a) Pairwise RMSE",
            "Nearby radiosonde RMSE (mm)",
            "Model-corrected RMSE (mm)",
            "lower",
        ),
        (
            "mae_mm",
            "(b) Pairwise MAE",
            "Nearby radiosonde MAE (mm)",
            "Model-corrected MAE (mm)",
            "lower",
        ),
        (
            "r2",
            "(c) Pairwise R²",
            "Nearby radiosonde R²",
            "Model-corrected R²",
            "higher",
        ),
    ]

    markers = {
        "CORE": "o",
        "EXTENDED": "^",
    }

    for ax, specification in zip(axes[:3], specifications):
        metric, title, xlabel, ylabel, direction = specification

        x_name = f"{metric}_Nearby_RS"
        y_name = f"{metric}_ML"

        finite = (
            np.isfinite(data[x_name])
            & np.isfinite(data[y_name])
        )
        subset_all = data.loc[finite].copy()

        lower = min(
            subset_all[x_name].min(),
            subset_all[y_name].min(),
        )
        upper = max(
            subset_all[x_name].max(),
            subset_all[y_name].max(),
        )

        span = upper - lower if upper > lower else 1.0
        lower -= 0.04 * span
        upper += 0.04 * span

        for group in ("CORE", "EXTENDED"):
            subset = subset_all[
                subset_all["group"] == group
            ]

            ax.scatter(
                subset[x_name],
                subset[y_name],
                marker=markers[group],
                s=25 if group == "CORE" else 38,
                alpha=0.75,
                linewidths=0.55,
                label=f"{group} (n={len(subset)})",
            )

        ax.plot(
            [lower, upper],
            [lower, upper],
            linestyle="--",
            linewidth=0.95,
        )

        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, pad=5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(
            True,
            linewidth=0.35,
            alpha=0.35,
        )

        if direction == "lower":
            count = int(
                (
                    subset_all[y_name]
                    < subset_all[x_name]
                ).sum()
            )
            descriptor = "lower"
        else:
            count = int(
                (
                    subset_all[y_name]
                    > subset_all[x_name]
                ).sum()
            )
            descriptor = "higher"

        total = len(subset_all)

        ax.text(
            0.04,
            0.96,
            f"{count}/{total} pairs {descriptor}\n"
            f"({100.0 * count / total:.1f}%)",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.2,
            bbox={
                "boxstyle": "round,pad=0.25",
                "alpha": 0.78,
            },
        )

        ax.xaxis.set_major_locator(
            MaxNLocator(nbins=5)
        )
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=5)
        )

    axes[0].legend(
        loc="lower right",
        frameon=True,
        fontsize=6.8,
        handletextpad=0.4,
    )

    summary = improvement_summary(data)
    ax = axes[3]

    metric_order = ["RMSE", "MAE", "R²"]
    group_order = ["Overall", "CORE", "EXTENDED"]

    x = np.arange(len(metric_order))
    width = 0.24

    for index, group in enumerate(group_order):
        values = [
            summary.loc[
                (summary["Group"] == group)
                & (summary["Metric"] == metric),
                "Improved (%)",
            ].iloc[0]
            for metric in metric_order
        ]

        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width=width,
            label=group,
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 1.5,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.6,
            )

    ax.axhline(
        50.0,
        linestyle="--",
        linewidth=0.85,
    )
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_order)
    ax.set_ylabel("Station pairs improved (%)")
    ax.set_title(
        "(d) Improvement frequency",
        pad=5,
    )
    ax.grid(
        True,
        axis="y",
        linewidth=0.35,
        alpha=0.35,
    )
    ax.legend(
        loc="lower right",
        frameon=True,
        fontsize=6.8,
    )

    fig.tight_layout(
        pad=0.8,
        w_pad=1.1,
        h_pad=1.2,
    )

    save_figure(fig, output_base)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pairs",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--min-pair-n",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "figure_gnss_collocated_composite_jag"
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.pairs.exists():
        raise FileNotFoundError(args.pairs)

    data = prepare_pair_data(
        args.pairs,
        args.min_pair_n,
    )

    plot_composite(
        data,
        args.output,
    )

    print(
        f"Station pairs included: {len(data)} "
        f"(N >= {args.min_pair_n})"
    )
    print(
        f"Outputs written with base name: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()
