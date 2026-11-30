#!/usr/bin/env python3
"""
Repair narrow internal longitude seams in gridded IWV NetCDF files.

Designed for the 0-degree VMF3 seam produced by longitude wrap/interpolation.
Only internal columns that are almost entirely NaN and are bounded by valid
columns on both sides are repaired. ERA5 and unrelated variables are untouched
unless explicitly selected.

Usage
-----
python 65_fix_zero_meridian_seam.py file1.nc file2.nc ...
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import xarray as xr


LON_CANDIDATES = ("lon", "longitude", "LONGITUDE", "x")
TARGET_NAME_TOKENS = (
    "vmf3",
    "ml",
    "corrected",
    "correct",
    "predicted",
    "prediction",
)


def find_lon_name(ds: xr.Dataset) -> str:
    for name in LON_CANDIDATES:
        if name in ds.coords and ds[name].ndim == 1:
            return name
    for name in LON_CANDIDATES:
        if name in ds.dims and name in ds:
            return name
    raise KeyError(
        "Cannot find a one-dimensional longitude coordinate. "
        f"Available coordinates: {list(ds.coords)}"
    )


def is_target_variable(name: str, da: xr.DataArray, lon_name: str) -> bool:
    if lon_name not in da.dims:
        return False
    if not np.issubdtype(da.dtype, np.floating):
        return False

    lower = name.lower()
    return any(token in lower for token in TARGET_NAME_TOKENS)


def repair_internal_nan_columns(
    da: xr.DataArray,
    lon_name: str,
    min_nan_fraction: float = 0.90,
    min_neighbor_valid_fraction: float = 0.75,
    max_seam_columns: int = 8,
) -> tuple[xr.DataArray, list[int]]:
    """
    Fill narrow internal all/mostly-NaN longitude columns by linear interpolation
    between the nearest valid columns to the west and east.

    The function works with variables of arbitrary dimensionality as long as
    longitude is one of the dimensions.
    """
    lon_axis = da.get_axis_num(lon_name)
    values = np.asarray(da.values, dtype=np.float64)
    moved = np.moveaxis(values, lon_axis, -1)

    nlon = moved.shape[-1]
    if nlon < 3:
        return da, []

    flat = moved.reshape(-1, nlon)
    finite_fraction = np.mean(np.isfinite(flat), axis=0)
    nan_fraction = 1.0 - finite_fraction

    candidates = np.where(nan_fraction >= min_nan_fraction)[0]
    candidates = candidates[(candidates > 0) & (candidates < nlon - 1)]

    if candidates.size == 0:
        return da, []

    # Build contiguous candidate groups.
    groups: list[list[int]] = []
    current = [int(candidates[0])]
    for idx in candidates[1:]:
        idx = int(idx)
        if idx == current[-1] + 1:
            current.append(idx)
        else:
            groups.append(current)
            current = [idx]
    groups.append(current)

    lon = np.asarray(da[lon_name].values, dtype=np.float64)
    repaired_columns: list[int] = []

    for group in groups:
        if len(group) > max_seam_columns:
            continue

        left = group[0] - 1
        right = group[-1] + 1

        if finite_fraction[left] < min_neighbor_valid_fraction:
            continue
        if finite_fraction[right] < min_neighbor_valid_fraction:
            continue

        x_left = lon[left]
        x_right = lon[right]
        if not np.isfinite(x_left) or not np.isfinite(x_right):
            continue
        if x_right <= x_left:
            continue

        left_values = flat[:, left]
        right_values = flat[:, right]
        valid_rows = np.isfinite(left_values) & np.isfinite(right_values)

        if not np.any(valid_rows):
            continue

        for col in group:
            weight = (lon[col] - x_left) / (x_right - x_left)
            interpolated = (
                (1.0 - weight) * left_values[valid_rows]
                + weight * right_values[valid_rows]
            )

            missing_here = ~np.isfinite(flat[valid_rows, col])
            row_indices = np.flatnonzero(valid_rows)
            target_rows = row_indices[missing_here]
            flat[target_rows, col] = interpolated[missing_here]
            repaired_columns.append(col)

    if not repaired_columns:
        return da, []

    repaired = flat.reshape(moved.shape)
    repaired = np.moveaxis(repaired, -1, lon_axis)

    out = xr.DataArray(
        repaired.astype(da.dtype, copy=False),
        dims=da.dims,
        coords=da.coords,
        attrs=da.attrs,
        name=da.name,
    )
    return out, sorted(set(repaired_columns))


def repair_file(path: Path, backup: bool = False) -> None:
    if not path.exists():
        raise FileNotFoundError(path)

    print(f"\nChecking: {path}")

    # Load into memory so the source file can be safely replaced on Windows.
    with xr.open_dataset(path) as source:
        ds = source.load()

    lon_name = find_lon_name(ds)
    lon = np.asarray(ds[lon_name].values, dtype=np.float64)

    if lon.ndim != 1 or np.any(np.diff(lon) <= 0):
        raise ValueError(
            f"Longitude coordinate '{lon_name}' must be one-dimensional "
            "and strictly increasing in the generated NetCDF."
        )

    changed = False

    for name in list(ds.data_vars):
        da = ds[name]
        if not is_target_variable(name, da, lon_name):
            continue

        fixed, columns = repair_internal_nan_columns(da, lon_name)
        if not columns:
            continue

        ds[name] = fixed
        changed = True
        locations = ", ".join(f"{lon[j]:.6g}°" for j in columns)
        print(f"  Fixed {name}: {locations}")

    if not changed:
        print("  No narrow internal VMF3/ML seam found; file unchanged.")
        return

    tmp = path.with_name(path.name + ".repairing.tmp")

    if backup:
        backup_path = path.with_suffix(path.suffix + ".bak")
        if not backup_path.exists():
            backup_path.write_bytes(path.read_bytes())
            print(f"  Backup: {backup_path}")

    # Avoid copying problematic source encodings such as contiguous/chunksizes.
    encoding = {}
    for name, da in ds.data_vars.items():
        var_encoding = {}
        if "_FillValue" in da.encoding:
            var_encoding["_FillValue"] = da.encoding["_FillValue"]
        encoding[name] = var_encoding

    ds.to_netcdf(tmp, encoding=encoding)
    ds.close()
    os.replace(tmp, path)
    print("  Saved repaired NetCDF.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repair the narrow 0-degree VMF3/ML NaN seam in IWV NetCDF files."
    )
    parser.add_argument("files", nargs="+", type=Path, help="NetCDF files to repair")
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Create one .bak copy before replacing each NetCDF.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    failures = []

    for path in args.files:
        try:
            repair_file(path, backup=args.backup)
        except Exception as exc:
            failures.append((path, exc))
            print(f"ERROR: {path}: {exc}")

    if failures:
        details = "\n".join(f"{p}: {e}" for p, e in failures)
        raise SystemExit(f"\nFailed to repair {len(failures)} file(s):\n{details}")


if __name__ == "__main__":
    main()
