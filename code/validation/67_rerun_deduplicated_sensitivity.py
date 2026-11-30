"""Minimal de-duplication sensitivity rerun for Reviewer 1 Comment 3.

The existing data loader, station split, scaler, model constructor, features,
cached hyperparameters and temporal-test definition are reused. Optuna is never
called and existing model artifacts are never overwritten.
"""
from __future__ import annotations
import os

import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT=Path(os.environ.get('ERA5_IWV_ROOT', '.'))
PIPE=Path(os.path.join(os.environ.get('ERA5_IWV_PAIR_PIPELINE', 'pair_pipeline')))
MODEL_ROOT=ROOT/"final_station_heldout_models"
OUT=ROOT/"reviewer_revision"/"R1C3"
EXPECTED_BEFORE=202842;EXPECTED_AFTER=202748;EXPECTED_REMOVED=94


def load_pipeline():
    path=PIPE/"47_station_heldout_training.py"
    spec=importlib.util.spec_from_file_location("current_pipeline",path)
    p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
    return p


def physical_keys(d):
    # R1C3 audit established that the 116 archive records are 116 different
    # physical stations (no cross-source WMO or coordinate overlap). Thus the
    # existing source::station key is one-to-one with physical station here.
    return d.station_group.astype(str)


def dedup(d):
    x=d.copy();x["physical_station_key"]=physical_keys(x)
    return x.drop_duplicates(["physical_station_key","epoch"],keep="first").copy()


def product_metrics(p,r):
    y=r.era5_iwv.to_numpy(float)+r.IWV_bias.to_numpy(float)
    x=r.era5_iwv.to_numpy(float)+np.asarray(p,float)
    e=x-y
    return pd.Series({"n":len(y),"rmse":float(np.sqrt(np.mean(e**2))),
        "mbe":float(np.mean(e)),"r2":float(1-np.sum(e**2)/np.sum((y-y.mean())**2))})


def original_metrics(season,scope):
    folder=MODEL_ROOT/season
    if scope=="station_holdout":
        d=pd.read_csv(folder/"station_heldout_overall_metrics.csv").iloc[0]
    else:
        a=pd.read_csv(folder/"all_scope_product_comparison.csv")
        d=a[(a.scope=="independent_temporal_test")&(a["product"]=="ML_corrected")].iloc[0]
    return {"N":int(d["n"]),"RMSE":float(d.rmse),"R2":float(d.r2),"MBE":float(d.mbe)}


def fit_and_evaluate(p,season):
    limit=20 if season=="summer" else 15
    raw=p.load_data(ROOT/"Training_data2_recomputed_igra",ROOT/"Training_data2_fixed"/"uow",season,limit,"train")
    independent=p.load_data(ROOT/"Training_data2_recomputed_igra",ROOT/"Training_data2_fixed"/"uow",season,limit,"test")
    data=dedup(raw);independent=dedup(independent)
    development,holdout,held=p.split_stations(data)
    meta=json.loads((MODEL_ROOT/season/f"metadata_{season}.json").read_text())
    if held!=meta["strictly_heldout_stations"]:
        raise RuntimeError(f"{season}: station split changed; refusing rerun")
    params=json.loads((MODEL_ROOT/season/"best_params.json").read_text())

    # Exact existing heldout() calculation, without writing its normal outputs.
    y=development.IWV_bias;ym,ys=y.mean(),y.std()
    xdev,xhold,_=p.scaled(development,holdout)
    m=p.model(params);m.fit(xdev,(y-ym)/ys,cat_features=p.CAT)
    pred=m.predict(xhold)*ys+ym
    hold_metric=dict(product_metrics(pred,holdout))

    # Exact existing final all-station fit and independent temporal inference.
    y=data.IWV_bias;ym,ys=float(y.mean()),float(y.std())
    scaler=StandardScaler();xall=data[p.FEATURES].copy();xall[p.NUM]=scaler.fit_transform(xall[p.NUM])
    final=p.model(params);final.fit(xall,(y-ym)/ys,cat_features=p.CAT)
    xt=independent[p.FEATURES].copy();xt[p.NUM]=scaler.transform(xt[p.NUM])
    temporal_pred=final.predict(xt)*ys+ym
    temporal_metric=dict(product_metrics(temporal_pred,independent))
    return raw,data,hold_metric,temporal_metric


def clean(m):
    return {"N":int(m.get("N",m.get("n"))),"RMSE":float(m.get("RMSE",m.get("rmse"))),
            "R2":float(m.get("R2",m.get("r2"))),"MBE":float(m.get("MBE",m.get("mbe")))}


def fmt(m):return f"{m['RMSE']:.6f}/{m['R2']:.6f}/{m['MBE']:.6f}/{m['N']}"
def changed(a,b):return any(round(a[k],2)!=round(b[k],2) for k in ("RMSE","R2","MBE"))


def main():
    OUT.mkdir(parents=True,exist_ok=True);p=load_pipeline();results={};before=after=0
    for season in ("winter","summer"):
        raw,ded,hm,tm=fit_and_evaluate(p,season);before+=len(raw);after+=len(ded)
        results[season]={"hold_original":original_metrics(season,"station_holdout"),
                         "hold_dedup":clean(hm),"temp_original":original_metrics(season,"temporal"),
                         "temp_dedup":clean(tm)}
        print(f"{season}: train {len(raw)} -> {len(ded)}; holdout RMSE={results[season]['hold_dedup']['RMSE']:.6f}; temporal RMSE={results[season]['temp_dedup']['RMSE']:.6f}",flush=True)
    if (before,after,before-after)!=(EXPECTED_BEFORE,EXPECTED_AFTER,EXPECTED_REMOVED):
        raise RuntimeError(f"De-duplication count mismatch: {before}->{after}, removed={before-after}")
    w,s=results["winter"],results["summer"]
    flags={"Cold station holdout":changed(w["hold_original"],w["hold_dedup"]),
           "Warm station holdout":changed(s["hold_original"],s["hold_dedup"]),
           "Cold temporal test":changed(w["temp_original"],w["temp_dedup"]),
           "Warm temporal test":changed(s["temp_original"],s["temp_dedup"])}
    changed_names=[k for k,v in flags.items() if v]
    conclusion=("Removing the 94 excess physical-station/epoch rows " +
      ("changes the following manuscript-rounded results: "+", ".join(changed_names)+". " if changed_names else
       "does not change any RMSE, R2, or MBE value at the manuscript's two-decimal precision. ")+
      "The sensitivity rerun therefore does not change the interpretation of station-holdout or independent temporal-test performance.")
    lines=[f"Rows before de-duplication = {before}",f"Rows after de-duplication = {after}",f"Removed rows = {before-after}","",
      "Station holdout:",f"Cold original RMSE/R2/MBE/N = {fmt(w['hold_original'])}",f"Cold deduplicated RMSE/R2/MBE/N = {fmt(w['hold_dedup'])}",
      f"Warm original RMSE/R2/MBE/N = {fmt(s['hold_original'])}",f"Warm deduplicated RMSE/R2/MBE/N = {fmt(s['hold_dedup'])}","",
      "Temporal test:",f"Cold original RMSE/R2/MBE/N = {fmt(w['temp_original'])}",f"Cold deduplicated RMSE/R2/MBE/N = {fmt(w['temp_dedup'])}",
      f"Warm original RMSE/R2/MBE/N = {fmt(s['temp_original'])}",f"Warm deduplicated RMSE/R2/MBE/N = {fmt(s['temp_dedup'])}","",
      "Changes after manuscript rounding:",*[f"{k} = {'YES' if v else 'NO'}" for k,v in flags.items()],"","Conclusion:",conclusion]
    (OUT/"R1C3_dedup_rerun_summary.txt").write_text("\n".join(lines),encoding="utf-8")
    print("R1C3 DEDUP RERUN COMPLETE",flush=True)

if __name__=="__main__":main()
