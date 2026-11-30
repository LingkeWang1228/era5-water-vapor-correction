"""Build leakage-free ERA5/VMF3/ML IWV grids at 0.25 or 0.1 degree.

The NetCDF is the durable intermediate product. Plotting can subsequently be
repeated with 64_plot_grid_iwv_netcdf.py without rerunning ERA5 processing or ML.
"""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import xarray as xr
from catboost import CatBoostRegressor
from scipy.spatial import cKDTree

FEATURES = [
    "sin_doy", "cos_doy", "sin_hour", "cos_hour", "era5_iwv", "vmf3_iwv",
    "surface_temp", "surface_pressure", "latitude", "longitude", "height",
    "thick_low", "thick_mid", "thick_high", "tropopause", "lapse_low",
    "lapse_mid", "lapse_high", "Flag", "month",
]
NUM = ["era5_iwv", "vmf3_iwv", "surface_temp", "surface_pressure",
       "latitude", "longitude", "height"]
DEM_RECORD = "6211553"
DEM_NAME = "copernicus_DSM_30arcsec_mood_bbox_epsg4326.tif"


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--era5-file", required=True, type=Path)
    p.add_argument("--vmf3-file", required=True, type=Path,
                   help="TU Wien VMF3 ASCII .H00/.H06/... or a NetCDF grid")
    p.add_argument("--target-time", required=True)
    p.add_argument("--resolution", type=float, choices=(0.1, 0.25), default=0.25)
    p.add_argument("--model-root", type=Path, default=Path(
        os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'final_station_heldout_models')))
    p.add_argument("--dem-file", type=Path, default=Path("cache") / DEM_NAME)
    p.add_argument("--vmf3-orography", type=Path, default=Path(
        os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'orography_ell_1x1')))
    p.add_argument("--igra-catalog", type=Path, default=Path(
        os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'igra2_europe_2021_2025.xlsx')))
    p.add_argument("--uow-catalog", type=Path, default=Path(
        os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'rs_list.xlsx')))
    p.add_argument("--output-dir", type=Path, default=Path("grid_iwv_results"))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--skip-quicklook", action="store_true")
    return p.parse_args()


def download_dem(path: Path):
    if path.exists() and path.stat().st_size > 100_000_000:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = requests.get(f"https://zenodo.org/api/records/{DEM_RECORD}", timeout=60)
    meta.raise_for_status()
    files = meta.json()["files"]
    item = next((x for x in files if x["key"] == DEM_NAME), None)
    if item is None:
        raise RuntimeError(f"{DEM_NAME} not present in Zenodo record {DEM_RECORD}")
    url = item["links"].get("content") or item["links"]["self"]
    part = path.with_suffix(path.suffix + ".part")
    headers = {}
    mode = "wb"
    if part.exists():
        headers["Range"] = f"bytes={part.stat().st_size}-"
        mode = "ab"
    with requests.get(url, stream=True, timeout=(30, 300), headers=headers) as r:
        if r.status_code == 200 and mode == "ab":
            mode = "wb"
        r.raise_for_status()
        with part.open(mode) as f:
            for block in r.iter_content(1024 * 1024):
                if block:
                    f.write(block)
    part.replace(path)


def target_axis(values, resolution):
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    # Anchor the target grid at the ERA5 domain's first cell centre so that
    # 0.25-degree output is exactly collocated with native ERA5.
    return np.round(np.arange(lo, hi + resolution / 2, resolution), 8)


def dem_to_grid(path, lat, lon):
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    # Target coordinates are cell centres. GDAL average aggregates all source
    # pixels overlapping each output cell (30 or 12 source pixels per side).
    dy = abs(float(np.diff(lat[:2])[0])); dx = abs(float(np.diff(lon[:2])[0]))
    west, east = lon.min() - dx / 2, lon.max() + dx / 2
    south, north = lat.min() - dy / 2, lat.max() + dy / 2
    dst = np.full((len(lat), len(lon)), np.nan, np.float32)
    transform = from_bounds(west, south, east, north, len(lon), len(lat))
    with rasterio.open(path) as src:
        reproject(
            source=rasterio.band(src, 1), destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            src_nodata=src.nodata, dst_transform=transform,
            dst_crs="EPSG:4326", dst_nodata=np.nan,
            resampling=Resampling.average,
        )
    # Raster rows are north-to-south; lat coordinate below is south-to-north.
    dst = np.flipud(dst)
    finite = dst[np.isfinite(dst)]
    if finite.size == 0:
        raise RuntimeError("DEM does not overlap ERA5 domain")
    # This Zenodo derivative stores millimetres, not metres.
    if np.nanpercentile(np.abs(finite), 95) > 20_000:
        dst /= 1000.0
    return dst


def load_era5(path, lat, lon):
    ds = xr.open_dataset(path)
    ren = {}
    for c in ds.coords:
        cl = c.lower()
        if cl in ("latitude", "lat"): ren[c] = "latitude"
        if cl in ("longitude", "lon"): ren[c] = "longitude"
        if cl in ("pressure_level", "level", "plev"): ren[c] = "level"
    ds = ds.rename(ren)
    missing = {"z", "t", "r"} - set(ds.data_vars)
    if missing:
        raise RuntimeError(f"ERA5 missing pressure-level variables: {sorted(missing)}")
    for d in list(ds.dims):
        if d not in ("level", "latitude", "longitude"):
            ds = ds.isel({d: 0})
    ds = ds.sortby("latitude").sortby("longitude")
    out = ds[["z", "t", "r"]].interp(
        latitude=xr.DataArray(lat, dims="latitude"),
        longitude=xr.DataArray(lon, dims="longitude"))
    return (np.asarray(out.level, float),
            np.asarray(out.z, np.float64) / 9.80665,
            np.asarray(out.t, np.float64),
            np.asarray(out.r, np.float64))


def interp_height(z, v, h, log=False):
    """Column-wise interpolation/extrapolation at height h."""
    if log:
        v = np.log(np.maximum(v, 1e-12))
    below = np.sum(z <= h[None, :, :], axis=0) - 1
    k = np.clip(below, 0, z.shape[0] - 2)
    kk = k[None, :, :]
    z0 = np.take_along_axis(z, kk, axis=0)[0]
    z1 = np.take_along_axis(z, kk + 1, axis=0)[0]
    v0 = np.take_along_axis(v, kk, axis=0)[0]
    v1 = np.take_along_axis(v, kk + 1, axis=0)[0]
    ans = v0 + (v1 - v0) * (h - z0) / np.maximum(z1 - z0, 1e-6)
    return np.exp(ans) if log else ans, below


def integrate_at_height(z, p_hpa, t, e_hpa, h):
    """ERA5 IWV, Tm and surface variables at the DEM height."""
    ts, below = interp_height(z, t, h)
    ps, _ = interp_height(z, np.broadcast_to(
        p_hpa[:, None, None], z.shape), h, log=True)
    es, _ = interp_height(z, e_hpa, h, log=True)
    sat = 6.1094 * np.exp(17.625 * (ts - 273.15) / (ts - 273.15 + 243.04))
    es = np.minimum(es, sat)

    k1, k2, k3 = 77.604, 64.79, 377600.0
    n = k1 * (p_hpa[:, None, None] - e_hpa) / t + k2 * e_hpa / t + k3 * e_hpa / t**2
    nd = k1 * (p_hpa[:, None, None] - e_hpa) / t
    a = e_hpa / t
    b = e_hpa / t**2

    def suffix_integral(q):
        seg = 0.5 * (q[:-1] + q[1:]) * (z[1:] - z[:-1])
        return np.concatenate((np.flip(np.cumsum(np.flip(seg, axis=0), axis=0), axis=0),
                               np.zeros_like(seg[:1])), axis=0)
    sn, snd, sa, sb = map(suffix_integral, (n, nd, a, b))
    k = np.clip(below, -1, z.shape[0] - 2)
    upper = np.clip(k + 1, 0, z.shape[0] - 1)
    uu = upper[None, :, :]
    zu = np.take_along_axis(z, uu, axis=0)[0]
    nu = np.take_along_axis(n, uu, axis=0)[0]
    ndu = np.take_along_axis(nd, uu, axis=0)[0]
    au = np.take_along_axis(a, uu, axis=0)[0]
    bu = np.take_along_axis(b, uu, axis=0)[0]
    nh = k1 * (ps - es) / ts + k2 * es / ts + k3 * es / ts**2
    ndh = k1 * (ps - es) / ts
    ah, bh = es / ts, es / ts**2
    dz = np.maximum(zu - h, 0)

    def at(qsuffix, qh, qu):
        su = np.take_along_axis(qsuffix, uu, axis=0)[0]
        return 0.5 * (qh + qu) * dz + su
    iztd = at(sn, nh, nu); izhd = at(snd, ndh, ndu)
    ia = at(sa, ah, au); ib = at(sb, bh, bu)
    zwd_m = (iztd - izhd) / 1e6
    tm = ia / np.maximum(ib, 1e-12)
    pi = 1e8 / (1000 * 461.522 * (22.1 + 373900 / tm))
    iwv_mm = zwd_m * 1000 * pi
    invalid = (~np.isfinite(h)) | (h >= z[-1])
    for x in (iwv_mm, zwd_m, tm, ts, ps):
        x[invalid] = np.nan
    return iwv_mm, zwd_m, tm, ts, ps


def pressure_features(level, z, t):
    def at(p):
        i = int(np.nanargmin(np.abs(level - p)))
        if abs(level[i] - p) > 1:
            raise RuntimeError(f"ERA5 pressure level {p} hPa absent")
        return z[i], t[i]
    z850,t850=at(850); z700,t700=at(700); z500,t500=at(500)
    z300,t300=at(300); z100,_=at(100)
    lapse = lambda ta,tb,za,zb: 1000*(tb-ta)/np.maximum(zb-za, 1e-6)
    return dict(
        thick_low=z700-z850, thick_mid=z500-z700, thick_high=z300-z500,
        tropopause=z100, lapse_low=lapse(t850,t700,z850,z700),
        lapse_mid=lapse(t700,t500,z700,z500),
        lapse_high=lapse(t500,t300,z500,z300))


def load_vmf3(path, oro_path, lat, lon, height, surface_temp_c):
    if path.suffix.lower() in (".nc", ".nc4"):
        ds = xr.open_dataset(path)
        name = next((n for n in ("zwd", "ZWD", "vmf3_zwd") if n in ds), None)
        if name is None: raise RuntimeError("VMF3 NetCDF has no ZWD variable")
        da = ds[name]
        ren = {c: ("latitude" if c.lower() in ("lat","latitude") else
                   "longitude" if c.lower() in ("lon","longitude") else c)
               for c in da.coords}
        zwd = np.asarray(da.rename(ren).interp(latitude=lat, longitude=lon))
    else:
        a = np.loadtxt(path, comments="!")
        if a.shape[1] < 6:
            raise RuntimeError("VMF3 ASCII must contain lat lon ah aw zhd zwd")
        vf = pd.DataFrame({"lat":a[:,0], "lon":a[:,1] % 360, "zwd":a[:,5]})
        lats=np.sort(vf.lat.unique()); lons=np.sort(vf.lon.unique())
        z0=vf.pivot(index="lat",columns="lon",values="zwd").reindex(
            index=lats,columns=lons).to_numpy()
        raw=np.loadtxt(oro_path).ravel()
        if raw.size != 180*360:
            raise RuntimeError(f"Unexpected VMF3 orography size {raw.size}")
        oro=np.flipud(raw.reshape(180,360))
        # VMF files use 1-degree centres. Correct each source node to zero
        # height, interpolate, then correct to the target DEM height.
        base=z0*np.exp(oro/2000.0)
        da=xr.DataArray(base,coords={"latitude":lats,"longitude":lons},
                        dims=("latitude","longitude"))
        qlon=np.mod(lon,360)
        interp=da.interp(latitude=lat,longitude=qlon)
        zwd=np.asarray(interp)*np.exp(-height/2000.0)
    # Match the training-data reconstruction exactly: Bevis-type Tm from the
    # height-corrected ERA5 surface temperature.
    tm = 70.2 + 0.72 * (surface_temp_c + 273.15)
    pi = 1e8 / (1000 * 461.5 * (22.1 + 373900 / tm))
    return zwd, zwd*1000*pi


def flags_for_grid(igra, uow, lat2, lon2):
    rows=[]
    for p in (igra,uow):
        if not p.exists(): continue
        d=pd.read_excel(p)
        cols={c.lower():c for c in d.columns}
        la=cols.get("latitude") or cols.get("lat")
        lo=cols.get("longitude") or cols.get("lon")
        fl=cols.get("flag")
        if la and lo and fl:
            rows.append(d[[la,lo,fl]].rename(columns={la:"lat",lo:"lon",fl:"Flag"}))
    if not rows:
        raise RuntimeError("No latitude/longitude/Flag station catalog available")
    d=pd.concat(rows,ignore_index=True).apply(pd.to_numeric,errors="coerce").dropna()
    xyz=lambda la,lo: np.c_[np.cos(np.deg2rad(la))*np.cos(np.deg2rad(lo)),
                            np.cos(np.deg2rad(la))*np.sin(np.deg2rad(lo)),
                            np.sin(np.deg2rad(la))]
    tree=cKDTree(xyz(d.lat.to_numpy(),d.lon.to_numpy()))
    dist,idx=tree.query(xyz(lat2.ravel(),lon2.ravel()))
    km=6371.0088*2*np.arcsin(np.minimum(dist/2,1))
    return d.Flag.to_numpy()[idx].reshape(lat2.shape).astype(np.int16), km.reshape(lat2.shape)


def quicklook(nc, png):
    import matplotlib.pyplot as plt
    ds=xr.open_dataset(nc)
    names=["era5_iwv","vmf3_iwv","ml_corrected_iwv","dem"]
    titles=["ERA5 IWV","VMF3 IWV","ML-corrected IWV","Area-mean DEM"]
    fig,axs=plt.subplots(1,4,figsize=(16,4.2),constrained_layout=True)
    lo=float(np.nanpercentile(np.r_[ds.era5_iwv.values.ravel(),
        ds.vmf3_iwv.values.ravel(),ds.ml_corrected_iwv.values.ravel()],1))
    hi=float(np.nanpercentile(np.r_[ds.era5_iwv.values.ravel(),
        ds.vmf3_iwv.values.ravel(),ds.ml_corrected_iwv.values.ravel()],99))
    for i,(ax,n,t) in enumerate(zip(axs,names,titles)):
        kw={} if n=="dem" else {"vmin":lo,"vmax":hi,"cmap":"turbo"}
        m=ax.pcolormesh(ds.longitude,ds.latitude,ds[n],shading="auto",**kw)
        ax.set_title(f"({chr(97+i)}) {t}");ax.set_xlabel("Longitude")
        if i==0: ax.set_ylabel("Latitude")
        fig.colorbar(m,ax=ax,label="m" if n=="dem" else "IWV (mm)")
    fig.savefig(png,dpi=300,bbox_inches="tight");plt.close(fig)


def main():
    a=cli(); epoch=pd.Timestamp(a.target_time)
    season="winter" if epoch.month in (11,12,1,2,3,4) else "summer"
    model_dir=a.model_root/season
    meta_path=model_dir/f"metadata_{season}.json"
    meta=json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["features"] != FEATURES:
        raise RuntimeError("Saved model feature order differs from this program")
    a.output_dir.mkdir(parents=True,exist_ok=True)
    stem=f"grid_iwv_{epoch:%Y%m%d_%H%M}_{str(a.resolution).replace('.','p')}deg"
    nc=a.output_dir/f"{stem}.nc"; audit=a.output_dir/f"{stem}_audit.json"
    if nc.exists() and not a.overwrite:
        print(f"REUSE {nc}")
        if not a.skip_quicklook: quicklook(nc,a.output_dir/f"{stem}_quicklook.png")
        return
    download_dem(a.dem_file)
    base=xr.open_dataset(a.era5_file)
    latname=next(c for c in base.coords if c.lower() in ("lat","latitude"))
    lonname=next(c for c in base.coords if c.lower() in ("lon","longitude"))
    lat=target_axis(base[latname].values,a.resolution)
    lon=target_axis(base[lonname].values,a.resolution)
    base.close()
    dem=dem_to_grid(a.dem_file,lat,lon)
    level,z,t,rh=load_era5(a.era5_file,lat,lon)
    sat=6.1094*np.exp(17.625*(t-273.15)/(t-273.15+243.04))
    e=np.clip(rh,0,100)/100*sat
    era_iwv,era_zwd,tm,ts,ps=integrate_at_height(z,level,t,e,dem)
    diag=pressure_features(level,z,t)
    surface_temp_c=ts-273.15
    vmf_zwd,vmf_iwv=load_vmf3(
        a.vmf3_file,a.vmf3_orography,lat,lon,dem,surface_temp_c)
    lon2,lat2=np.meshgrid(lon,lat)
    flag,flagdist=flags_for_grid(a.igra_catalog,a.uow_catalog,lat2,lon2)
    doy=epoch.dayofyear; hour=epoch.hour+epoch.minute/60
    fields=dict(
        sin_doy=np.full_like(dem,np.sin(2*np.pi*doy/365.25)),
        cos_doy=np.full_like(dem,np.cos(2*np.pi*doy/365.25)),
        sin_hour=np.full_like(dem,np.sin(2*np.pi*hour/24)),
        cos_hour=np.full_like(dem,np.cos(2*np.pi*hour/24)),
        era5_iwv=era_iwv,vmf3_iwv=vmf_iwv,surface_temp=surface_temp_c,
        surface_pressure=ps,latitude=lat2,longitude=lon2,height=dem,
        Flag=flag,month=np.full_like(flag,epoch.month),**diag)
    frame=pd.DataFrame({n:np.asarray(fields[n]).ravel() for n in FEATURES})
    valid=np.isfinite(frame[FEATURES].to_numpy(float)).all(axis=1)
    valid &= frame.height.to_numpy() <= float(meta["height_max_m"])
    outside=np.zeros(len(frame),np.int16)
    for n,b in meta.get("feature_stats",{}).items():
        if n in frame and n not in ("sin_doy","cos_doy","sin_hour","cos_hour"):
            v=frame[n].to_numpy(float); outside += ((v<b["min"])|(v>b["max"]))
    pred=np.full(len(frame),np.nan)
    x=frame.loc[valid,FEATURES].copy()
    x[["Flag","month"]]=x[["Flag","month"]].astype(int)
    scaler=joblib.load(model_dir/f"scaler_{season}.joblib")
    x[NUM]=scaler.transform(x[NUM])
    model=CatBoostRegressor();model.load_model(model_dir/f"catboost_{season}.cbm")
    pred[valid]=model.predict(x)*meta["y_std"]+meta["y_mean"]
    shape=dem.shape
    data={n:(("latitude","longitude"),np.asarray(fields[n],np.float32))
          for n in FEATURES if n not in ("latitude","longitude","height")}
    data.update({
        "dem":(("latitude","longitude"),dem.astype("float32")),
        "era5_zwd":(("latitude","longitude"),era_zwd.astype("float32")),
        "era5_tm":(("latitude","longitude"),tm.astype("float32")),
        "vmf3_zwd":(("latitude","longitude"),vmf_zwd.astype("float32")),
        "predicted_iwv_bias":(("latitude","longitude"),pred.reshape(shape).astype("float32")),
        "ml_corrected_iwv":(("latitude","longitude"),
                            (era_iwv+pred.reshape(shape)).astype("float32")),
        "model_height_eligible":(("latitude","longitude"),
                                 (dem<=meta["height_max_m"]).astype("int8")),
        "outside_training_range_count":(("latitude","longitude"),
                                        outside.reshape(shape).astype("int16")),
        "nearest_flag_station_distance_km":(("latitude","longitude"),
                                            flagdist.astype("float32")),
    })
    out=xr.Dataset(data,coords={"latitude":lat,"longitude":lon})
    out.attrs.update(target_time=str(epoch),season=season,
        model=str(model_dir/f"catboost_{season}.cbm"),
        formula="ML_IWV = ERA5_IWV + predicted(RS_IWV - ERA5_IWV)",
        dem_source=f"Zenodo record {DEM_RECORD}; Copernicus GLO-30 derivative",
        dem_resampling="GDAL average over source pixels overlapping each output cell",
        vmf3_height_correction="ZWD(h)=interp[ZWD_grid*exp(H_grid/2000)]*exp(-h/2000)",
        climate_flag_method="nearest training radiosonde station Flag")
    units={"dem":"m","era5_iwv":"mm","vmf3_iwv":"mm","ml_corrected_iwv":"mm",
           "predicted_iwv_bias":"mm","era5_zwd":"m","vmf3_zwd":"m",
           "era5_tm":"K","surface_temp":"degree_Celsius","surface_pressure":"hPa"}
    for n,u in units.items(): out[n].attrs["units"]=u
    enc={n:{"zlib":True,"complevel":4,"shuffle":True}
         for n in out.data_vars}
    out.to_netcdf(nc,encoding=enc)
    report=dict(output=str(nc),target_time=str(epoch),season=season,
        resolution_deg=a.resolution,grid_points=int(dem.size),
        model_eligible_points=int(valid.sum()),
        height_ineligible_points=int(np.sum(dem>meta["height_max_m"])),
        any_feature_outside_training_range_points=int(np.sum(outside>0)),
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (a.era5_file,a.vmf3_file,meta_path)})
    audit.write_text(json.dumps(report,indent=2),encoding="utf-8")
    if not a.skip_quicklook: quicklook(nc,a.output_dir/f"{stem}_quicklook.png")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
