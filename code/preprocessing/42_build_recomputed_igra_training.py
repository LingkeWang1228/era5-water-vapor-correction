"""Match recomputed IGRA IWV to rebuilt height-consistent ERA5/VMF3 features."""
import os
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

FEAT = [
    "era5_iwv", "surface_temp", "surface_pressure", "surface_dew_point",
    "thick_low", "thick_mid", "thick_high", "tropopause",
    "lapse_low", "lapse_mid", "lapse_high", "vmf3_iwv",
]


def decode_epoch(d):
    doy = np.rint(
        np.mod(np.arctan2(d.sin_doy, d.cos_doy), 2 * np.pi)
        * 365 / (2 * np.pi)
    ).astype(int)
    doy = np.where(doy == 0, 365, doy)
    hour = (
        np.mod(np.arctan2(d.sin_hour, d.cos_hour), 2 * np.pi)
        * 24 / (2 * np.pi)
    )
    base = pd.to_datetime(
        d.year.astype(int).astype(str)
        + "-"
        + pd.Series(doy, index=d.index).astype(str).str.zfill(3),
        format="%Y-%j",
    )
    return base + pd.to_timedelta(hour, unit="h")


def load_workbook_products(folder):
    parts = []
    for book in sorted(folder.glob("*.xlsx")):
        d = pd.read_excel(book)
        sid = book.stem.removeprefix("TRAIN_dataset_")
        d["station_key"] = "igra::" + sid
        d["epoch"] = decode_epoch(d)
        parts.append(d[["station_key", "epoch"] + FEAT])
    if not parts:
        raise RuntimeError(f"No completed IGRA workbooks found in {folder}")
    return (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(["station_key", "epoch"])
        .sort_values(["station_key", "epoch"])
    )


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument(
        "--rs-dir", type=Path,
        default=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'RS_iwv_igra_recomputed')),
    )
    ap.add_argument(
        "--products", type=Path,
        default=here / "full_training_rebuild_manifest" / "rebuilt_6h_features.csv",
    )
    ap.add_argument(
        "--fixed-training-dir", type=Path,
        default=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'Training_data2_fixed', 'igra')),
    )
    ap.add_argument(
        "--stations", type=Path,
        default=here / "full_training_rebuild_manifest" / "rebuild_stations.csv",
    )
    ap.add_argument(
        "--out", type=Path,
        default=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'Training_data2_recomputed_igra')),
    )
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    rs = pd.read_csv(
        a.rs_dir / "igra_rs_iwv_profiles.csv",
        dtype={"station": str, "station_key": str},
        parse_dates=["epoch", "epoch_nominal"],
    )
    rs = rs[
        (rs["epoch"] >= pd.Timestamp("2021-11-01"))
        & (rs["epoch"] < pd.Timestamp("2025-12-01"))
    ].copy()
    if a.products.exists():
        p = pd.read_csv(a.products, dtype={"station_key": str}, parse_dates=["epoch"])
        product_mode = "6H_PRODUCT_CACHE"
    else:
        p = load_workbook_products(a.fixed_training_dir)
        product_mode = "COMPLETED_STATION_WORKBOOKS"
    p = (
        p.drop_duplicates(["station_key", "epoch"])
        .set_index(["station_key", "epoch"])
        .sort_index()
    )
    st = pd.read_csv(a.stations, dtype={"site": str})
    st = st[st.source == "igra"].set_index("station_key")

    rows, missing = [], []
    for r in rs.itertuples(index=False):
        if product_mode == "6H_PRODUCT_CACHE":
            lo = r.epoch.floor("6h")
            hi = lo if r.epoch == lo else lo + pd.Timedelta(hours=6)
            keys = [(r.station_key, lo), (r.station_key, hi)]
            if any(k not in p.index for k in keys):
                missing.append({
                    "station": r.station, "station_key": r.station_key,
                    "epoch": r.epoch, "reason": "missing_6h_bracket",
                })
                continue
            a0, a1 = p.loc[keys[0]], p.loc[keys[1]]
            w = 0 if hi == lo else (r.epoch - lo) / (hi - lo)
            v = {c: float(a0[c] + w * (a1[c] - a0[c])) for c in FEAT}
        else:
            try:
                station_product = p.loc[r.station_key]
            except KeyError:
                missing.append({
                    "station": r.station, "station_key": r.station_key,
                    "epoch": r.epoch, "reason": "station_missing",
                })
                continue
            ix = station_product.index.get_indexer(
                [r.epoch], method="nearest", tolerance=pd.Timedelta(hours=3)
            )[0]
            if ix < 0:
                missing.append({
                    "station": r.station, "station_key": r.station_key,
                    "epoch": r.epoch, "reason": "no_workbook_epoch_within_3h",
                })
                continue
            src = station_product.iloc[ix]
            v = {c: float(src[c]) for c in FEAT}

        m = st.loc[r.station_key]
        doy = r.epoch.dayofyear
        hour = r.epoch.hour + r.epoch.minute / 60
        rows.append({
            "station": r.station, "epoch": r.epoch, "rs_iwv": r.iwv_mm,
            "IWV_bias": r.iwv_mm - v["era5_iwv"], "year": r.epoch.year,
            "sin_doy": np.sin(2*np.pi*doy/365),
            "cos_doy": np.cos(2*np.pi*doy/365),
            "sin_hour": np.sin(2*np.pi*hour/24),
            "cos_hour": np.cos(2*np.pi*hour/24),
            **v, "latitude": m.latitude, "longitude": m.longitude,
            "height": m.height,
        })

    miss = pd.DataFrame(missing)
    miss.to_csv(a.out / "missing_rebuilt_feature_pairs.csv", index=False)
    d = pd.DataFrame(rows)
    if d.empty:
        raise RuntimeError("No IGRA profiles matched rebuilt products")
    order = [
        "IWV_bias", "year", "sin_doy", "cos_doy", "sin_hour", "cos_hour",
        "era5_iwv", "surface_temp", "surface_pressure", "surface_dew_point",
        "latitude", "longitude", "height", "thick_low", "thick_mid",
        "thick_high", "tropopause", "lapse_low", "lapse_mid", "lapse_high",
        "vmf3_iwv",
    ]
    audit = []
    for sid, g in d.groupby("station"):
        g = g.sort_values("epoch")
        g[order].round(8).to_excel(
            a.out / f"TRAIN_dataset_{sid}.xlsx", index=False
        )
        audit.append({
            "station": sid, "rows": len(g), "rs_iwv_mean": g.rs_iwv.mean(),
            "era5_iwv_mean": g.era5_iwv.mean(),
            "vmf3_iwv_mean": g.vmf3_iwv.mean(),
            "bias_mean": g.IWV_bias.mean(),
            "bias_rmse": np.sqrt(np.mean(g.IWV_bias**2)),
            "bias_positive_pct": 100*(g.IWV_bias > 0).mean(),
            "first_epoch": g.epoch.min(), "last_epoch": g.epoch.max(),
        })
    pd.DataFrame(audit).to_csv(
        a.out / "recomputed_igra_training_station_audit.csv", index=False
    )
    d.to_csv(a.out / "recomputed_igra_matched_all_rows.csv", index=False)
    match_rate = len(d) / (len(d) + len(miss))
    summary = {
        "product_mode": product_mode,
        "accepted_rs_profiles": len(rs),
        "matched_training_rows": len(d),
        "missing_feature_rows": len(miss),
        "match_rate": match_rate,
        "stations_output": int(d.station.nunique()),
        "safe_for_training": bool(
            match_rate >= .99 and d.station.nunique() == 54
            and np.isfinite(d[order]).all().all()
        ),
    }
    (a.out / "recomputed_igra_training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if not summary["safe_for_training"]:
        raise SystemExit(
            "NOT READY FOR TRAINING: inspect missing pairs/QC; "
            "do not silently discard valid IGRA profiles"
        )


if __name__ == "__main__":
    main()
