#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create a compact JAG/Elsevier-style four-epoch IWV comparison figure.

Revision: the fourth-column radiosonde panels omit latitude-axis labels,
and the corrected product is displayed as "Model-corrected IWV".

Required packages
-----------------
numpy, pandas, xarray, matplotlib, cartopy

Example
-------
python 64_plot_grid_iwv_jag_model_corrected_fixed.py ^
  grid_iwv_results/grid_iwv_20250128_0000_0p25deg.nc ^
  grid_iwv_results/grid_iwv_20250501_0000_0p25deg.nc ^
  grid_iwv_results/grid_iwv_20250601_0000_0p25deg.nc ^
  grid_iwv_results/grid_iwv_20251101_0000_0p25deg.nc ^
  --rs-file ^
  final_station_heldout_models/winter/independent_temporal_test_predictions.csv ^
  final_station_heldout_models/summer/independent_temporal_test_predictions.csv ^
  --rs-iwv-column rs_iwv ^
  --output grid_iwv_results/figure_spatial_iwv_jag

Outputs
-------
figure_spatial_iwv_jag.png
figure_spatial_iwv_jag.tif
figure_spatial_iwv_jag.pdf
"""

from __future__ import annotations

import argparse
import re
import string
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter


# ---------------------------------------------------------------------------
# Publication style
# ---------------------------------------------------------------------------

MM_TO_INCH = 1.0 / 25.4

# Elsevier double-column artwork width: approximately 190 mm.
FIGURE_WIDTH_MM = 190.0
FIGURE_HEIGHT_MM = 143.0

FONT_FAMILY = "DejaVu Sans"
BASE_FONT_SIZE = 7.0
TITLE_FONT_SIZE = 7.4
DATE_FONT_SIZE = 8.2
COLORBAR_FONT_SIZE = 7.0

DEFAULT_CMAP = "turbo"

LON_NAMES = ("lon", "longitude", "LONGITUDE", "x")
LAT_NAMES = ("lat", "latitude", "LATITUDE", "y")

ERA5_CANDIDATES = (
    "era5_iwv",
    "iwv_era5",
    "era5",
    "era5_tcwv",
    "tcwv_era5",
)
VMF3_CANDIDATES = (
    "vmf3_iwv",
    "iwv_vmf3",
    "vmf3",
)
ML_CANDIDATES = (
    "ml_corrected_iwv",
    "corrected_iwv",
    "iwv_corrected",
    "ml_iwv",
    "predicted_iwv",
    "bias_corrected_iwv",
)

RS_TIME_CANDIDATES = (
    "epoch",
    "datetime",
    "date_time",
    "timestamp",
    "time",
    "valid_time",
    "launch_time",
    "observation_time",
    "date",
)
RS_LAT_CANDIDATES = ("lat", "latitude", "station_lat", "station_latitude")
RS_LON_CANDIDATES = ("lon", "longitude", "station_lon", "station_longitude")


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT_FAMILY],
            "font.size": BASE_FONT_SIZE,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.50,
            "ytick.major.width": 0.50,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


# ---------------------------------------------------------------------------
# Data discovery
# ---------------------------------------------------------------------------

def find_name(
    available: Iterable[str],
    candidates: Iterable[str],
    description: str,
) -> str:
    available_list = list(available)
    lower_lookup = {name.lower(): name for name in available_list}

    for candidate in candidates:
        if candidate.lower() in lower_lookup:
            return lower_lookup[candidate.lower()]

    raise KeyError(
        f"Could not identify {description}. Available names are: "
        + ", ".join(available_list)
    )


def find_grid_variable(
    ds: xr.Dataset,
    candidates: Iterable[str],
    product_token: str,
) -> str:
    """
    Find a gridded variable first by exact candidates and then by token matching.
    """
    available = list(ds.data_vars)
    lower_lookup = {name.lower(): name for name in available}

    for candidate in candidates:
        if candidate.lower() in lower_lookup:
            return lower_lookup[candidate.lower()]

    token = product_token.lower()
    possible = [
        name
        for name in available
        if token in name.lower()
        and np.issubdtype(ds[name].dtype, np.number)
        and ds[name].ndim >= 2
    ]

    if product_token == "ml":
        possible = [
            name
            for name in available
            if any(
                key in name.lower()
                for key in ("ml", "corrected", "prediction", "predicted")
            )
            and np.issubdtype(ds[name].dtype, np.number)
            and ds[name].ndim >= 2
        ]

    if len(possible) == 1:
        return possible[0]

    raise KeyError(
        f"Could not uniquely identify the {product_token.upper()} variable. "
        f"Available variables: {available}"
    )


def squeeze_to_lat_lon(
    da: xr.DataArray,
    lat_name: str,
    lon_name: str,
) -> xr.DataArray:
    """
    Remove singleton dimensions and return a two-dimensional latitude-longitude
    field. If a non-spatial dimension remains with length > 1, the first item is
    used and a warning is printed.
    """
    da = da.squeeze(drop=True)

    for dim in list(da.dims):
        if dim not in (lat_name, lon_name):
            print(
                f"Warning: variable '{da.name}' contains extra dimension "
                f"'{dim}' with size {da.sizes[dim]}; using index 0."
            )
            da = da.isel({dim: 0})

    if lat_name not in da.dims or lon_name not in da.dims:
        raise ValueError(
            f"Variable '{da.name}' does not contain both spatial dimensions "
            f"'{lat_name}' and '{lon_name}'. Its dimensions are {da.dims}."
        )

    da = da.transpose(lat_name, lon_name)

    if np.any(np.diff(da[lat_name].values) < 0):
        da = da.sortby(lat_name)
    if np.any(np.diff(da[lon_name].values) < 0):
        da = da.sortby(lon_name)

    return da


def parse_target_time(ds: xr.Dataset, path: Path) -> pd.Timestamp:
    """
    Detect epoch from a time coordinate, metadata, or filename.
    """
    for name in ("time", "valid_time", "target_time", "datetime"):
        if name in ds.coords:
            values = np.asarray(ds[name].values).reshape(-1)
            if values.size:
                parsed = pd.to_datetime(values[0], errors="coerce")
                if not pd.isna(parsed):
                    return pd.Timestamp(parsed)

    for key in ("target_time", "valid_time", "time", "datetime"):
        if key in ds.attrs:
            parsed = pd.to_datetime(ds.attrs[key], errors="coerce")
            if not pd.isna(parsed):
                return pd.Timestamp(parsed)

    # Examples:
    # grid_iwv_20250128_0000_0p25deg.nc
    # grid_iwv_20250128_00_0p25deg.nc
    match = re.search(
        r"(?P<date>20\d{6})[_-]?(?P<time>\d{2}(?:\d{2})?)",
        path.stem,
    )
    if match:
        date_text = match.group("date")
        time_text = match.group("time")
        if len(time_text) == 2:
            time_text += "00"
        return pd.to_datetime(date_text + time_text, format="%Y%m%d%H%M")

    raise ValueError(
        f"Could not determine target time from dataset metadata or filename: {path}"
    )


def load_grid_file(path: Path) -> dict:
    with xr.open_dataset(path) as source:
        ds = source.load()

    lat_name = find_name(ds.coords, LAT_NAMES, "latitude coordinate")
    lon_name = find_name(ds.coords, LON_NAMES, "longitude coordinate")

    era5_name = find_grid_variable(ds, ERA5_CANDIDATES, "era5")
    vmf3_name = find_grid_variable(ds, VMF3_CANDIDATES, "vmf3")
    ml_name = find_grid_variable(ds, ML_CANDIDATES, "ml")

    era5 = squeeze_to_lat_lon(ds[era5_name], lat_name, lon_name)
    vmf3 = squeeze_to_lat_lon(ds[vmf3_name], lat_name, lon_name)
    ml = squeeze_to_lat_lon(ds[ml_name], lat_name, lon_name)

    return {
        "path": path,
        "time": parse_target_time(ds, path),
        "lat": np.asarray(era5[lat_name].values, dtype=float),
        "lon": np.asarray(era5[lon_name].values, dtype=float),
        "era5": np.asarray(era5.values, dtype=float),
        "vmf3": np.asarray(vmf3.values, dtype=float),
        "ml": np.asarray(ml.values, dtype=float),
        "variable_names": (era5_name, vmf3_name, ml_name),
    }


# ---------------------------------------------------------------------------
# Radiosonde handling
# ---------------------------------------------------------------------------

def normalize_longitudes(lon: pd.Series) -> pd.Series:
    values = pd.to_numeric(lon, errors="coerce")
    return ((values + 180.0) % 360.0) - 180.0


def load_radiosonde_files(
    files: list[Path],
    iwv_column: str,
) -> tuple[pd.DataFrame, str, str, str]:
    frames = []
    for path in files:
        frame = pd.read_csv(path, low_memory=False)
        frame["_source_file"] = str(path)
        frames.append(frame)

    if not frames:
        raise ValueError("At least one radiosonde CSV is required.")

    df = pd.concat(frames, ignore_index=True, sort=False)

    time_name = find_name(df.columns, RS_TIME_CANDIDATES, "radiosonde time column")
    lat_name = find_name(df.columns, RS_LAT_CANDIDATES, "radiosonde latitude column")
    lon_name = find_name(df.columns, RS_LON_CANDIDATES, "radiosonde longitude column")

    if iwv_column not in df.columns:
        raise KeyError(
            f"Radiosonde IWV column '{iwv_column}' was not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Parse the radiosonde epoch robustly. The current prediction CSV files
    # use the column name "epoch", commonly formatted as
    # "YYYY-MM-DD HH:MM:SS". pandas also handles ISO-8601 strings here.
    raw_time = df[time_name].astype(str).str.strip()
    parsed_time = pd.to_datetime(
        raw_time,
        errors="coerce",
        utc=True,
        format="mixed",
    )

    # Fallback for compact forms such as YYYYMMDDHH or YYYYMMDDHHMM.
    missing_time = parsed_time.isna()
    if missing_time.any():
        compact = raw_time[missing_time].str.replace(
            r"[^0-9]",
            "",
            regex=True,
        )

        for length, time_format in (
            (14, "%Y%m%d%H%M%S"),
            (12, "%Y%m%d%H%M"),
            (10, "%Y%m%d%H"),
            (8, "%Y%m%d"),
        ):
            use = compact.str.len().eq(length)
            if use.any():
                parsed_time.loc[compact.index[use]] = pd.to_datetime(
                    compact.loc[use],
                    format=time_format,
                    errors="coerce",
                    utc=True,
                )

    df[time_name] = parsed_time
    df[lat_name] = pd.to_numeric(df[lat_name], errors="coerce")
    df[lon_name] = normalize_longitudes(df[lon_name])
    df[iwv_column] = pd.to_numeric(df[iwv_column], errors="coerce")

    before_drop = len(df)
    df = df.dropna(
        subset=[time_name, lat_name, lon_name, iwv_column]
    ).copy()
    removed = before_drop - len(df)

    if removed:
        print(
            f"Warning: removed {removed} radiosonde rows because time, "
            "latitude, longitude, or IWV could not be parsed."
        )

    if df.empty:
        raise ValueError(
            "No valid radiosonde rows remain after parsing. "
            f"Detected columns: time='{time_name}', latitude='{lat_name}', "
            f"longitude='{lon_name}', IWV='{iwv_column}'."
        )

    df[time_name] = df[time_name].dt.tz_convert(None)

    print(
        f"Radiosonde input: {len(df):,} valid rows; "
        f"time column='{time_name}', latitude='{lat_name}', "
        f"longitude='{lon_name}', IWV='{iwv_column}'."
    )

    return df, time_name, lat_name, lon_name


def select_radiosonde_epoch(
    df: pd.DataFrame,
    target_time: pd.Timestamp,
    time_name: str,
    tolerance_minutes: float,
) -> pd.DataFrame:
    delta = (df[time_name] - target_time).abs()
    selected = df.loc[
        delta <= pd.Timedelta(minutes=tolerance_minutes)
    ].copy()

    if selected.empty:
        print(
            f"Warning: no radiosonde observations found within "
            f"±{tolerance_minutes:g} min of {target_time}."
        )
        return selected

    # If duplicate rows exist for one station/source epoch, keep the closest one.
    station_candidates = [
        name
        for name in (
            "station",
            "station_id",
            "station_name",
            "wmo",
            "wmo_id",
            "id",
        )
        if name in selected.columns
    ]
    if station_candidates:
        selected["_time_difference"] = (
            selected[time_name] - target_time
        ).abs()
        selected = (
            selected.sort_values("_time_difference")
            .drop_duplicates(station_candidates[0], keep="first")
            .drop(columns="_time_difference")
        )

    return selected


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def robust_limits(
    arrays: list[np.ndarray],
    station_values: np.ndarray,
    lower_percentile: float,
    upper_percentile: float,
) -> tuple[float, float]:
    values = []

    for array in arrays:
        finite = np.asarray(array)[np.isfinite(array)]
        if finite.size:
            values.append(finite)

    station_values = np.asarray(station_values, dtype=float)
    station_values = station_values[np.isfinite(station_values)]
    if station_values.size:
        values.append(station_values)

    if not values:
        return 0.0, 1.0

    combined = np.concatenate(values)
    vmin, vmax = np.nanpercentile(
        combined,
        [lower_percentile, upper_percentile],
    )

    # Round outward to visually clean limits.
    vmin = np.floor(vmin)
    vmax = np.ceil(vmax)

    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin = float(np.nanmin(combined))
        vmax = float(np.nanmax(combined))

    if vmax <= vmin:
        vmax = vmin + 1.0

    return float(vmin), float(vmax)


def add_map_background(
    ax,
    extent: tuple[float, float, float, float],
    lon_ticks: np.ndarray,
    lat_ticks: np.ndarray,
    show_ylabels: bool,
) -> None:
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    ax.add_feature(
        cfeature.LAND.with_scale("50m"),
        facecolor="white",
        edgecolor="none",
        zorder=0,
    )
    ax.coastlines(
        resolution="50m",
        linewidth=0.42,
        color="black",
        zorder=4,
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("50m"),
        linewidth=0.30,
        edgecolor="0.25",
        zorder=4,
    )

    ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
    ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())

    ax.xaxis.set_major_formatter(
        LongitudeFormatter(
            degree_symbol="°",
            number_format=".0f",
            dateline_direction_label=True,
        )
    )
    ax.yaxis.set_major_formatter(
        LatitudeFormatter(
            degree_symbol="°",
            number_format=".0f",
        )
    )

    ax.tick_params(
        axis="both",
        labelsize=BASE_FONT_SIZE - 0.4,
        pad=1.0,
        length=2.0,
    )

    if not show_ylabels:
        ax.tick_params(labelleft=False)

    for spine in ax.spines.values():
        spine.set_linewidth(0.55)
        spine.set_edgecolor("black")


def plot_figure(
    records: list[dict],
    radiosonde: pd.DataFrame,
    rs_time_name: str,
    rs_lat_name: str,
    rs_lon_name: str,
    rs_iwv_column: str,
    output_base: Path,
    scale_mode: str,
    cmap_name: str,
    tolerance_minutes: float,
    dpi: int,
    lower_percentile: float,
    upper_percentile: float,
) -> None:
    configure_matplotlib()

    if len(records) != 4:
        raise ValueError(
            f"This layout requires exactly four grid files; received {len(records)}."
        )

    records = sorted(records, key=lambda item: item["time"])

    # Prepare radiosonde selections and color limits.
    for record in records:
        record["rs"] = select_radiosonde_epoch(
            radiosonde,
            record["time"],
            rs_time_name,
            tolerance_minutes,
        )

    if scale_mode == "global":
        global_station_values = np.concatenate(
            [
                rec["rs"][rs_iwv_column].to_numpy(dtype=float)
                for rec in records
                if not rec["rs"].empty
            ]
        ) if any(not rec["rs"].empty for rec in records) else np.array([])

        global_limits = robust_limits(
            [
                rec[key]
                for rec in records
                for key in ("era5", "vmf3", "ml")
            ],
            global_station_values,
            lower_percentile,
            upper_percentile,
        )
    else:
        global_limits = None

    fig = plt.figure(
        figsize=(
            FIGURE_WIDTH_MM * MM_TO_INCH,
            FIGURE_HEIGHT_MM * MM_TO_INCH,
        ),
        dpi=150,
    )

    grid = fig.add_gridspec(
        nrows=4,
        ncols=5,
        width_ratios=(1.0, 1.0, 1.0, 1.0, 0.035),
        left=0.055,
        right=0.965,
        bottom=0.070,
        top=0.955,
        wspace=0.115,
        hspace=0.38,
    )

    projection = ccrs.PlateCarree()

    # White is used for model-corrected cells outside the applicability domain.
    cmap = mpl.colormaps[cmap_name].copy()
    cmap.set_bad("white")

    product_names = (
        "ERA5 IWV",
        "VMF3 IWV",
        "Model-corrected IWV",
        "Radiosonde IWV",
    )

    panel_letters = iter(string.ascii_lowercase)
    row_axes = []

    for row_index, record in enumerate(records):
        lon = record["lon"]
        lat = record["lat"]

        lon_min = float(np.nanmin(lon))
        lon_max = float(np.nanmax(lon))
        lat_min = float(np.nanmin(lat))
        lat_max = float(np.nanmax(lat))

        extent = (lon_min, lon_max, lat_min, lat_max)

        lon_start = np.ceil(lon_min / 10.0) * 10.0
        lon_end = np.floor(lon_max / 10.0) * 10.0
        lon_ticks = np.arange(lon_start, lon_end + 0.1, 10.0)

        lat_start = np.ceil(lat_min / 5.0) * 5.0
        lat_end = np.floor(lat_max / 5.0) * 5.0
        lat_ticks = np.arange(lat_start, lat_end + 0.1, 5.0)

        rs_epoch = record["rs"]
        rs_values = (
            rs_epoch[rs_iwv_column].to_numpy(dtype=float)
            if not rs_epoch.empty
            else np.array([], dtype=float)
        )

        if global_limits is None:
            vmin, vmax = robust_limits(
                [record["era5"], record["vmf3"], record["ml"]],
                rs_values,
                lower_percentile,
                upper_percentile,
            )
        else:
            vmin, vmax = global_limits

        norm = Normalize(vmin=vmin, vmax=vmax)
        axes_this_row = []

        for column_index in range(4):
            ax = fig.add_subplot(
                grid[row_index, column_index],
                projection=projection,
            )
            axes_this_row.append(ax)

            # Latitude labels are shown only on the first panel of each row.
            # The radiosonde panel in the fourth column has neither latitude
            # labels nor left-side y-axis tick marks.
            show_ylabels = column_index == 0

            add_map_background(
                ax,
                extent,
                lon_ticks,
                lat_ticks,
                show_ylabels=show_ylabels,
            )

            if column_index == 3:
                ax.tick_params(
                    axis="y",
                    which="both",
                    left=False,
                    right=False,
                    labelleft=False,
                    labelright=False,
                )

            if column_index < 3:
                key = ("era5", "vmf3", "ml")[column_index]
                ax.pcolormesh(
                    lon,
                    lat,
                    record[key],
                    transform=ccrs.PlateCarree(),
                    cmap=cmap,
                    norm=norm,
                    shading="auto",
                    rasterized=True,
                    zorder=1,
                )
            else:
                if not rs_epoch.empty:
                    ax.scatter(
                        rs_epoch[rs_lon_name].to_numpy(dtype=float),
                        rs_epoch[rs_lat_name].to_numpy(dtype=float),
                        c=rs_values,
                        transform=ccrs.PlateCarree(),
                        cmap=cmap,
                        norm=norm,
                        s=10.5,
                        marker="o",
                        edgecolors="black",
                        linewidths=0.28,
                        zorder=5,
                    )

            letter = next(panel_letters)

            # The third-column title is longer, so a slightly smaller font
            # prevents overlap while retaining the same bold publication style.
            panel_title_size = (
                TITLE_FONT_SIZE - 0.7
                if column_index == 2
                else TITLE_FONT_SIZE
            )

            ax.set_title(
                f"({letter}) {product_names[column_index]}",
                fontsize=panel_title_size,
                fontweight="bold",
                pad=2.7,
            )

        row_axes.append(axes_this_row)

        cax = fig.add_subplot(grid[row_index, 4])
        scalar_mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        scalar_mappable.set_array([])

        colorbar = fig.colorbar(
            scalar_mappable,
            cax=cax,
            orientation="vertical",
        )
        colorbar.locator = MaxNLocator(nbins=5)
        colorbar.update_ticks()
        colorbar.ax.tick_params(
            labelsize=COLORBAR_FONT_SIZE - 0.3,
            width=0.45,
            length=2.0,
            pad=1.8,
        )
        colorbar.outline.set_linewidth(0.50)
        colorbar.set_label(
            "IWV (mm)",
            fontsize=COLORBAR_FONT_SIZE,
            fontweight="bold",
            labelpad=4.0,
        )

    # Add a centered date label above each row after axes positions are known.
    fig.canvas.draw()

    for record, axes_this_row in zip(records, row_axes):
        left = axes_this_row[0].get_position().x0
        right = axes_this_row[-1].get_position().x1
        top = max(ax.get_position().y1 for ax in axes_this_row)

        fig.text(
            (left + right) / 2.0,
            top + 0.018,
            record["time"].strftime("%Y-%m-%d %H:%M UTC"),
            ha="center",
            va="bottom",
            fontsize=DATE_FONT_SIZE,
            fontweight="bold",
        )

    output_base.parent.mkdir(parents=True, exist_ok=True)

    png_path = output_base.with_suffix(".png")
    tif_path = output_base.with_suffix(".tif")
    pdf_path = output_base.with_suffix(".pdf")

    fig.savefig(
        png_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    fig.savefig(
        tif_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.02,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.02,
    )

    plt.close(fig)

    print("\nPublication figure created:")
    print(f"  PNG : {png_path}")
    print(f"  TIFF: {tif_path}")
    print(f"  PDF : {pdf_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot four gridded IWV epochs in a compact JAG/Elsevier-style layout."
        )
    )

    parser.add_argument(
        "grid_files",
        nargs=4,
        type=Path,
        help="Exactly four gridded IWV NetCDF files.",
    )
    parser.add_argument(
        "--rs-file",
        nargs="+",
        required=True,
        type=Path,
        help="One or more radiosonde prediction/observation CSV files.",
    )
    parser.add_argument(
        "--rs-iwv-column",
        default="rs_iwv",
        help="Radiosonde IWV column name. Default: rs_iwv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figure_spatial_iwv_jag"),
        help=(
            "Output path without extension. PNG, TIFF, and PDF are generated. "
            "Default: figure_spatial_iwv_jag"
        ),
    )
    parser.add_argument(
        "--scale-mode",
        choices=("row", "global"),
        default="row",
        help=(
            "'row' uses one shared scale for the four panels at each epoch; "
            "'global' uses one scale for the entire figure. Default: row"
        ),
    )
    parser.add_argument(
        "--cmap",
        default=DEFAULT_CMAP,
        help=f"Matplotlib colormap. Default: {DEFAULT_CMAP}",
    )
    parser.add_argument(
        "--time-tolerance-minutes",
        type=float,
        default=30.0,
        help="Radiosonde matching tolerance around each epoch. Default: 30",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=500,
        help="PNG/TIFF export resolution. Default: 500 dpi",
    )
    parser.add_argument(
        "--lower-percentile",
        type=float,
        default=1.0,
        help="Lower robust color-limit percentile. Default: 1",
    )
    parser.add_argument(
        "--upper-percentile",
        type=float,
        default=99.0,
        help="Upper robust color-limit percentile. Default: 99",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    missing = [
        path
        for path in [*args.grid_files, *args.rs_file]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "The following input files do not exist:\n"
            + "\n".join(str(path) for path in missing)
        )

    records = [load_grid_file(path) for path in args.grid_files]

    radiosonde, time_name, lat_name, lon_name = load_radiosonde_files(
        args.rs_file,
        args.rs_iwv_column,
    )

    plot_figure(
        records=records,
        radiosonde=radiosonde,
        rs_time_name=time_name,
        rs_lat_name=lat_name,
        rs_lon_name=lon_name,
        rs_iwv_column=args.rs_iwv_column,
        output_base=args.output,
        scale_mode=args.scale_mode,
        cmap_name=args.cmap,
        tolerance_minutes=args.time_tolerance_minutes,
        dpi=args.dpi,
        lower_percentile=args.lower_percentile,
        upper_percentile=args.upper_percentile,
    )


if __name__ == "__main__":
    main()
