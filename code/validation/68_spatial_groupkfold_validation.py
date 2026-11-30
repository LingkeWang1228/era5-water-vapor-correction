"""Minimal spatial-generalization analysis for Reviewer 1 Comment 4."""
from __future__ import annotations
import os

import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold

ROOT=Path(os.environ.get('ERA5_IWV_ROOT', '.'))
PIPE=Path(os.path.join(os.environ.get('ERA5_IWV_PAIR_PIPELINE', 'pair_pipeline')))
MODELS=ROOT/"final_station_heldout_models"
OUT=ROOT/"reviewer_revision"/"R1C4"
SEED=42
CLIMATE={1:"Temperate (C)",2:"Arid (B)",3:"Continental (D)"}
EXPECTED_ROWS={"winter":(103170,103076),"summer":(99672,99672)}


def pipeline():
    f=PIPE/"47_station_heldout_training.py"
    spec=importlib.util.spec_from_file_location("current_pipeline",f)
    p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p);return p


def dedup(d):
    # R1C3 proved source::station is one-to-one with physical station in the
    # actual 116-station inventory. It is therefore the audited physical key.
    x=d.copy();x["physical_station"]=x.station_group.astype(str)
    return x.drop_duplicates(["physical_station","epoch"],keep="first").copy()


def metric(y,x):
    y=np.asarray(y,float);x=np.asarray(x,float);e=x-y
    return {"N":len(y),"RMSE":float(np.sqrt(np.mean(e**2))),
            "R2":float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),
            "MBE":float(np.mean(e))}


def haversine(lat,lon,lats,lons):
    p1=np.deg2rad(lat);p2=np.deg2rad(np.asarray(lats));dp=p2-p1
    dl=np.deg2rad(np.asarray(lons)-lon)
    a=np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 6371.0088*2*np.arcsin(np.sqrt(np.clip(a,0,1)))


def station_frame(d):
    return d.groupby("physical_station",as_index=False).agg(
        source=("source","first"),station=("station","first"),Flag=("Flag","first"),
        latitude=("latitude","median"),longitude=("longitude","median"),
        elevation_m=("height","median"),observations=("epoch","size"))


def representation(label,d):
    s=station_frame(d);cl=s.Flag.map(CLIMATE).fillna("Flag "+s.Flag.astype(str))
    counts=cl.value_counts().sort_index()
    return (f"{label}: stations={len(s)}; climate="+
            ", ".join(f"{k}:{v}" for k,v in counts.items())+
            f"; elevation min/median/max={s.elevation_m.min():.1f}/{s.elevation_m.median():.1f}/{s.elevation_m.max():.1f} m; "
            f"latitude={s.latitude.min():.2f} to {s.latitude.max():.2f} deg N; "
            f"longitude={s.longitude.min():.2f} to {s.longitude.max():.2f} deg E; "
            "sources="+", ".join(f"{k}:{v}" for k,v in s.source.value_counts().sort_index().items()))


def existing_holdout_audit(p,season,data):
    dev,hold,ids=p.split_stations(data)
    saved=json.loads((MODELS/season/f"metadata_{season}.json").read_text())
    if ids!=saved["strictly_heldout_stations"]:
        raise RuntimeError(f"{season}: existing holdout IDs do not reproduce")
    if set(dev.physical_station)&set(hold.physical_station):
        raise RuntimeError(f"{season}: physical-station leakage in existing split")
    return dev,hold,ids


def cross_validate(p,season,data):
    params=json.loads((MODELS/season/"best_params.json").read_text())
    groups=data.physical_station;folds=GroupKFold(n_splits=5)
    fold_rows=[];station_rows=[];pooled=[]
    for fold,(tr,te) in enumerate(folds.split(data,groups=groups),1):
        train=data.iloc[tr].copy();test=data.iloc[te].copy()
        tr_sites=set(train.physical_station);te_sites=set(test.physical_station)
        if tr_sites&te_sites:raise RuntimeError(f"{season} fold {fold}: leakage")
        y=train.IWV_bias;ym,ys=y.mean(),y.std()
        xtr,xte,_=p.scaled(train,test);m=p.model(params)
        m.fit(xtr,(y-ym)/ys,cat_features=p.CAT)
        pb=m.predict(xte)*ys+ym
        truth=test.era5_iwv.to_numpy()+test.IWV_bias.to_numpy()
        pred=test.era5_iwv.to_numpy()+pb
        fm=metric(truth,pred)
        fold_rows.append({"Season":season.capitalize(),"Fold":fold,
            "Training_stations":len(tr_sites),"Test_stations":len(te_sites),**fm})
        q=test[["physical_station","source","station","Flag","latitude","longitude","height","epoch"]].copy()
        q["truth_iwv"]=truth;q["predicted_iwv"]=pred;pooled.append(q)
        trmeta=station_frame(train)
        for site,g in q.groupby("physical_station"):
            lat=float(g.latitude.median());lon=float(g.longitude.median())
            nearest=float(haversine(lat,lon,trmeta.latitude,trmeta.longitude).min())
            sm=metric(g.truth_iwv,g.predicted_iwv)
            station_rows.append({"Season":season.capitalize(),"Fold":fold,
                "Physical_station":site,"Archive_source":g.source.iloc[0],
                "Archive_station_ID":g.station.iloc[0],"Climate_Flag":int(g.Flag.iloc[0]),
                "Climate_zone":CLIMATE.get(int(g.Flag.iloc[0]),f"Flag {int(g.Flag.iloc[0])}"),
                "Latitude":lat,"Longitude":lon,"Elevation_m":float(g.height.median()),
                "Nearest_training_station_km":nearest,**sm})
        print(f"{season} fold {fold}/5 stations={len(tr_sites)}/{len(te_sites)} N={len(test)} RMSE={fm['RMSE']:.6f}",flush=True)
    pooled=pd.concat(pooled,ignore_index=True)
    pm=metric(pooled.truth_iwv,pooled.predicted_iwv)
    return pd.DataFrame(fold_rows),pd.DataFrame(station_rows),pm


def distance_analysis(s):
    rows=[];text=[]
    for season,g in s.groupby("Season",sort=False):
        p=pearsonr(g.Nearest_training_station_km,g.RMSE)
        sp=spearmanr(g.Nearest_training_station_km,g.RMSE)
        text.append(f"{season}: Pearson r={p.statistic:.3f} (p={p.pvalue:.3g}); Spearman rho={sp.statistic:.3f} (p={sp.pvalue:.3g})")
        b=pd.cut(g.Nearest_training_station_km,[-np.inf,100,200,np.inf],right=False,
                 labels=["<100 km","100-200 km",">200 km"])
        for label in b.cat.categories:
            z=g[b==label]
            rows.append({"Season":season,"Distance_bin":label,"N_stations":len(z),
                "Mean_station_RMSE":z.RMSE.mean() if len(z) else np.nan,
                "Median_station_RMSE":z.RMSE.median() if len(z) else np.nan})
    return pd.DataFrame(rows),text


def original_rmse(season):
    return float(pd.read_csv(MODELS/season/"station_heldout_overall_metrics.csv").iloc[0].rmse)


def main():
    OUT.mkdir(parents=True,exist_ok=True);p=pipeline();allfold=[];allstation=[];pooled={};audits={}
    for season in ("winter","summer"):
        limit=15 if season=="winter" else 20
        raw=p.load_data(ROOT/"Training_data2_recomputed_igra",ROOT/"Training_data2_fixed"/"uow",season,limit,"train")
        data=dedup(raw);dev,hold,ids=existing_holdout_audit(p,season,data)
        if (len(raw),len(data)) != EXPECTED_ROWS[season]:
            raise RuntimeError(
                f"{season}: unexpected de-duplication count "
                f"{len(raw)} -> {len(data)}; expected {EXPECTED_ROWS[season]}"
            )
        audits[season]=(dev,hold,ids,len(raw),len(data))
        f,s,pm=cross_validate(p,season,data);allfold.append(f);allstation.append(s);pooled[season]=pm
    folds=pd.concat(allfold,ignore_index=True);stations=pd.concat(allstation,ignore_index=True)
    bins,relations=distance_analysis(stations)
    # Requested fold file also contains pooled and fold-distribution statistics
    # as explicit record types, without conflating them with individual folds.
    extras=[]
    for season in ("winter","summer"):
        label=season.capitalize();z=folds[folds.Season==label]
        extras += [
          {"Season":label,"Fold":"POOLED","Training_stations":np.nan,"Test_stations":116,
           **pooled[season]},
          {"Season":label,"Fold":"FOLD_RMSE_SUMMARY","Training_stations":np.nan,"Test_stations":np.nan,
           "N":int(z.N.sum()),"RMSE":float(z.RMSE.mean()),"R2":np.nan,
           "MBE":np.nan,"Fold_RMSE_SD":float(z.RMSE.std(ddof=1)),
           "Fold_RMSE_min":float(z.RMSE.min()),"Fold_RMSE_max":float(z.RMSE.max())}]
    folds["Fold_RMSE_SD"]=np.nan;folds["Fold_RMSE_min"]=np.nan;folds["Fold_RMSE_max"]=np.nan
    foldout=pd.concat([folds,pd.DataFrame(extras)],ignore_index=True)
    foldout.to_csv(OUT/"R1C4_fold_metrics.csv",index=False,float_format="%.6f")
    stations.to_csv(OUT/"R1C4_station_distance_metrics.csv",index=False,float_format="%.6f")
    lines=["Existing holdout:",f"Seed = {SEED}"]
    for season in ("winter","summer"):
        dev,hold,ids,before,after=audits[season]
        lines += [f"{season.capitalize()} training stations = {dev.physical_station.nunique()}",
          f"{season.capitalize()} holdout stations = {hold.physical_station.nunique()}",
          f"{season.capitalize()} holdout station IDs = {', '.join(ids)}",
          f"{season.capitalize()} climate/elevation representation = {representation('train',dev)} | {representation('holdout',hold)}"]
    lines += ["","5-fold GroupKFold:"]
    for season in ("winter","summer"):
        label=season.capitalize();z=folds[folds.Season==label];pm=pooled[season]
        lines += [f"{label} pooled RMSE/R2/MBE = {pm['RMSE']:.6f}/{pm['R2']:.6f}/{pm['MBE']:.6f} (N={pm['N']})",
          f"{label} fold RMSE mean +/- SD = {z.RMSE.mean():.6f} +/- {z.RMSE.std(ddof=1):.6f} mm; min/max={z.RMSE.min():.6f}/{z.RMSE.max():.6f} mm"]
    lines += ["","Distance analysis:",f"Cold/overall relationship = {relations[0]}",f"Warm/overall relationship = {relations[1]}","Distance-bin results ="]
    for r in bins.itertuples():lines.append(f"{r.Season} {r.Distance_bin}: N={r.N_stations}, mean RMSE={r.Mean_station_RMSE:.3f} mm, median RMSE={r.Median_station_RMSE:.3f} mm")
    comparisons=[]
    consistency=[]
    for season in ("winter","summer"):
        old=original_rmse(season);new=pooled[season]["RMSE"]
        z=folds[folds.Season==season.capitalize()]
        within=bool(z.RMSE.min() <= old <= z.RMSE.max())
        comparisons.append(f"{season.capitalize()} original single holdout={old:.3f} mm; 5-fold pooled={new:.3f} mm")
        consistency.append(
            f"{season.capitalize()}: original is {'within' if within else 'outside'} the five-fold RMSE range; "
            f"pooled difference={(new-old):+.3f} mm ({(new/old-1)*100:+.1f}%)"
        )
    lines += ["",f"Comparison with original holdout = {'; '.join(comparisons)}",
      f"Main conclusion = Every physical station was tested once with zero held-station observations in training. {'; '.join(consistency)}. Spatial generalization is summarized by these leakage-free results without asserting a distance effect unless supported by the correlations above."]
    (OUT/"R1C4_spatial_validation_summary.txt").write_text("\n".join(lines),encoding="utf-8")
    print("R1C4 COMPLETE",flush=True)

if __name__=="__main__":main()
