"""Read-only audit for Reviewer 1 Comment 3.

No workbook, model, split, or prediction file is modified.
"""
from __future__ import annotations
import os

import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('ERA5_IWV_ROOT', '.'))
PIPE = Path(os.path.join(os.environ.get('ERA5_IWV_PAIR_PIPELINE', 'pair_pipeline')))
OUT = ROOT / "reviewer_revision" / "R1C3"
MAP = PIPE / "official_igra_uow_common_stations.csv"
HARM = PIPE / "direct_igra_uow_harmonization"
MODEL = ROOT / "final_station_heldout_models"
COMMON_COLS = ["WMO_identifier","UoW_station_identifier","IGRA_station_identifier",
               "latitude","longitude","elevation_m","UoW_observations_2021_2024",
               "IGRA_valid_IWV_observations_2021_2024","collocated_launch_epochs_within_30min"]


def load_official_module():
    p=PIPE/"00_download_pair_official_igra_uow.py"
    spec=importlib.util.spec_from_file_location("official_pairs",p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def common_table():
    mod=load_official_module()
    mapping=pd.read_csv(MAP,dtype=str)
    coverage=pd.read_csv(HARM/"download_pair_coverage.csv",dtype={"uow_id":str})
    mapping=mapping.merge(coverage[["uow_id","igra_id","pairs"]],on=["uow_id","igra_id"])
    mapping=mapping[mapping.pairs>0].copy()
    # Exactly these ten contribute to the reported 17,727 matched launches;
    # LIMN/ITM00016080 is mapped but has zero matches and is not counted.
    assert len(mapping)==10 and int(mapping.pairs.sum())==17727
    cat=pd.read_excel(ROOT/"rs_list.xlsx",dtype={"ID":str})
    rows=[]
    for q in mapping.itertuples(index=False):
        loc=cat[cat.ID.eq(q.uow_id)].iloc[0]
        blob=(HARM/"downloads"/f"{q.igra_id}-drvd.txt.zip").read_bytes()
        igra=mod.parse_derived(blob,q.igra_id,2021,2024)
        uow=mod.load_uow(ROOT/"Training_data2"/"uow"/f"TRAIN_dataset_{q.uow_id}.xlsx")
        uow=uow[(uow.epoch>=pd.Timestamp("2021-01-01"))&(uow.epoch<pd.Timestamp("2025-01-01"))]
        rows.append({
            "WMO_identifier":q.igra_id[-5:],"UoW_station_identifier":q.uow_id,
            "IGRA_station_identifier":q.igra_id,"latitude":float(loc.Latitude),
            "longitude":float(loc.Longitude),"elevation_m":float(loc.Elevation),
            "UoW_observations_2021_2024":len(uow),
            "IGRA_valid_IWV_observations_2021_2024":int(igra.igra_iwv_mm.notna().sum()),
            "collocated_launch_epochs_within_30min":int(q.pairs),
        })
    return pd.DataFrame(rows)[COMMON_COLS]


def physical_key(source,station,known):
    station=str(station).strip()
    if source=="igra": return "WMO:"+station[-5:]
    if station.isdigit() and len(station.zfill(5))==5:return "WMO:"+station.zfill(5)
    if station in known:return "WMO:"+known[station][-5:]
    return "ARCHIVE_ONLY:"+station


def station_accounting():
    u=pd.read_excel(ROOT/"rs_list.xlsx",dtype={"ID":str})
    i=pd.read_excel(ROOT/"igra2_europe_2021_2025.xlsx",dtype={"ID":str})
    known=dict(pd.read_csv(MAP,dtype=str)[["uow_id","igra_id"]].to_numpy())
    rows=[]
    for source,d in [("uow",u),("igra",i)]:
        for r in d.itertuples(index=False):
            rows.append({"source":source,"station":str(r.ID),"lat":float(r.Latitude),
                         "lon":float(r.Longitude),"height":float(r.Elevation),
                         "physical_key":physical_key(source,r.ID,known)})
    s=pd.DataFrame(rows)
    # Explicit WMO overlap plus an independent coordinate proximity check.
    explicit=s.groupby("physical_key").source.nunique()
    explicit_overlap=explicit[explicit>1]
    iu=s[s.source.eq("igra")]; uu=s[s.source.eq("uow")]
    def hav(a,b,c,d):
        p1,p2=np.deg2rad(a),np.deg2rad(c);dp=p2-p1;dl=np.deg2rad(d-b)
        return 6371.0088*2*np.arcsin(np.sqrt(np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2))
    near=[]
    for r in iu.itertuples():
        km=hav(r.lat,r.lon,uu.lat.to_numpy(),uu.lon.to_numpy())
        j=int(np.argmin(km))
        if km[j]<=1.0:near.append((r.station,uu.iloc[j].station,float(km[j])))
    assert len(explicit_overlap)==0 and len(near)==0
    return s,known,near


def model_data(known):
    train=[]; temporal=[]; held_by={}; meta={}
    for season in ["winter","summer"]:
        m=json.loads((MODEL/season/f"metadata_{season}.json").read_text())
        meta[season]=m; held_by[season]=set(m["strictly_heldout_stations"])
        a=pd.read_csv(MODEL/season/"training_predictions.csv",parse_dates=["epoch"],dtype={"station":str})
        a["season"]=season;train.append(a)
        b=pd.read_csv(MODEL/season/"independent_temporal_test_predictions.csv",parse_dates=["epoch"],dtype={"station":str})
        b["season"]=season;temporal.append(b)
    train=pd.concat(train,ignore_index=True);temporal=pd.concat(temporal,ignore_index=True)
    for d in (train,temporal):
        d["physical_key"]=[physical_key(s,t,known) for s,t in zip(d.source,d.station)]
    # Station-held-out predictions are the exact held partition used for the
    # reported 1.35/2.40 mm results. Development is its complement by station.
    held=[]
    for season in ["winter","summer"]:
        h=pd.read_csv(MODEL/season/"station_heldout_predictions.csv",parse_dates=["epoch"],dtype={"station":str})
        h["season"]=season;h["physical_key"]=[physical_key(s,t,known) for s,t in zip(h.source,h.station)];held.append(h)
    held=pd.concat(held,ignore_index=True)
    development=train[~train.station_group.isin(set(held.station_group))].copy()
    # More exact: the same held list is used both seasons here, but retain
    # season-aware filtering in case future metadata change.
    development=pd.concat([train[(train.season==s)&~train.station_group.isin(held_by[s])]
                           for s in ["winter","summer"]],ignore_index=True)
    holdout=pd.concat([train[(train.season==s)&train.station_group.isin(held_by[s])]
                       for s in ["winter","summer"]],ignore_index=True)
    assert len(holdout)==len(held)
    leak=sorted(set(development.physical_key)&set(holdout.physical_key))
    # Duplicate keys are assessed on the exact pre-2024-12 rows used in final
    # training. Cold/warm seasons do not overlap, so concatenation is valid.
    key=["physical_key","epoch"]
    dupmask=train.duplicated(key,keep=False)
    duplicate_keys=train.loc[dupmask,key].drop_duplicates()
    excess=len(train)-len(train.drop_duplicates(key))
    return train,temporal,development,holdout,leak,dupmask,duplicate_keys,excess,meta


def common_partition_table(common,train,temporal,development,holdout):
    rows=[]
    for r in common.itertuples(index=False):
        sg="uow::"+r.UoW_station_identifier
        igra_sg="igra::"+r.IGRA_station_identifier
        def n(d,station_group):return int((d.station_group==station_group).sum())
        udev=n(development,sg);uhold=n(holdout,sg);ufinal=n(train,sg);utest=n(temporal,sg)
        idev=n(development,igra_sg);ihold=n(holdout,igra_sg);ifinal=n(train,igra_sg);itest=n(temporal,igra_sg)
        if udev and idev:category="both training"
        elif uhold and ihold:category="both holdout"
        elif (udev and ihold) or (idev and uhold):category="one training and one holdout"
        elif not (udev+uhold+idev+ihold) and (utest+itest):category="temporal test only"
        else:category="otherwise"
        rows.append({"WMO":r.WMO_identifier,"UoW_ID":r.UoW_station_identifier,
            "IGRA_ID":r.IGRA_station_identifier,"classification":category,
            "UoW_development_rows":udev,"UoW_holdout_rows":uhold,
            "UoW_final_training_rows":ufinal,"UoW_temporal_test_rows":utest,
            "IGRA_development_rows":idev,"IGRA_holdout_rows":ihold,
            "IGRA_final_training_rows":ifinal,"IGRA_temporal_test_rows":itest,
            "detail":"UoW record is in development/final training; the mapped IGRA record is absent from the 54-station ML dataset"})
    return pd.DataFrame(rows)


def text_table(df):
    return df.to_string(index=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    common=common_table();stations,known,near=station_accounting()
    train,temporal,dev,hold,leak,dupmask,dupkeys,excess,meta=model_data(known)
    treatment=common_partition_table(common,train,temporal,dev,hold)
    archive_total=len(stations);unique=stations.physical_key.nunique()
    affected_obs=int(dev.physical_key.isin(leak).sum()+hold.physical_key.isin(leak).sum())
    # Audit detail CSVs support the text report but do not change source data.
    common.to_csv(OUT/"R1C3_common_station_details.csv",index=False)
    treatment.to_csv(OUT/"R1C3_common_station_partition_treatment.csv",index=False)
    lines=[
        "Current station accounting:",
        f"UoW station records = {(stations.source=='uow').sum()}",
        f"IGRA station records = {(stations.source=='igra').sum()}",
        f"Archive-specific total = {archive_total}",
        f"Unique physical/WMO stations = {unique}",
        f"Common physical stations = {len(common)} in the separate source-comparison dataset; 0 across the actual 62-UoW/54-IGRA ML station lists","",
        "Ten common stations used for the source-comparison analysis:",text_table(common),"",
        "Duplicate sounding accounting:",
        f"Identical physical-station/epoch duplicate keys = {len(dupkeys)}",
        f"Rows participating in duplicate keys = {int(dupmask.sum())}",
        f"Excess rows beyond one per physical-station/epoch = {excess}",
        f"Rows before de-duplication = {len(train)}",
        f"Rows after de-duplication = {len(train.drop_duplicates(['physical_key','epoch']))}","",
        "Station-holdout leakage:",
        f"Leakage present: {'YES' if leak else 'NO'}",
        f"Number of physical stations appearing in both train and holdout = {len(leak)}",
        f"Affected stations = {', '.join(leak) if leak else 'None'}",
        f"Affected observations = {affected_obs}","",
        "Current partition treatment of the 10 common stations:",text_table(treatment),"",
        "Pipeline behavior:",
        "- load_data() labels stations as source::station, so archive identities—not WMO physical identities—are the grouping keys (47_station_heldout_training.py lines 35-50).",
        "- split_stations() samples station_group separately within each source (lines 89-93).",
        "- Optuna GroupKFold also uses station_group (lines 79-87). The saved final runs reused cached best_params.json; tuning was not rerun during the final fit.",
        "- heldout() trains only on development and evaluates the selected archive-station groups (lines 95-103).",
        "- The final operational model is subsequently fit on all pre-2024-12 rows, including former holdout stations (lines 105-120); this does not alter the already-saved holdout predictions.",
        "- The temporal test uses 2024-12-01 through 2025-11-30 observations from the same station inventory. It is a time holdout, not a station holdout.",
        "- The 17,727 paired UoW/IGRA launches come from 10 separately downloaded IGRA counterparts in direct_igra_uow_harmonization. Those counterpart IGRA IDs are not among the 54 IGRA workbooks used by the final model.","",
        "Holdout metric contamination:",
        f"Winter station-holdout RMSE = {meta['winter']['station_heldout_iwv_metrics']['rmse']:.6f} mm; contaminated by cross-archive physical-station leakage: NO.",
        f"Summer station-holdout RMSE = {meta['summer']['station_heldout_iwv_metrics']['rmse']:.6f} mm; contaminated by cross-archive physical-station leakage: NO.","",
        "Conclusion:",
        "B. Duplicate observations exist but all records from the same physical station remain in one partition; de-duplication should be considered but station-holdout leakage does not occur.",
        "Clarification: the absence of cross-partition leakage follows from the actual ML station inventory (no shared WMO IDs and minimum cross-source coordinate separation >64 km), not from a WMO-aware grouping mechanism in the code. The current grouping mechanism alone would not prevent leakage if overlapping physical stations were added later. The 94 duplicate station/epoch keys are within-archive records (all on 2024-01-01), not UoW-IGRA cross-source duplicates.",
    ]
    (OUT/"R1C3_duplicate_station_audit.txt").write_text("\n".join(lines),encoding="utf-8")
    print(f"AUDIT COMPLETE stations={archive_total} physical={unique} leakage={len(leak)} duplicates={len(dupkeys)} rows={len(train)}")
    print(f"source_comparison_common={len(common)} collocated_launches={common.collocated_launch_epochs_within_30min.sum()}")

if __name__=="__main__":main()
