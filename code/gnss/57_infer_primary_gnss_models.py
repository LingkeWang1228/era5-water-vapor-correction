import os
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
import joblib

HERE=Path(__file__).resolve().parent;DESIGN=HERE/'igra_ngl_validation_design';sys.path.insert(0,str(HERE));pipeline=__import__('47_station_heldout_training')
d=pd.read_csv(DESIGN/'primary98_gnss_features_202412_202511.csv',dtype={'site':str,'radiosonde':str},parse_dates=['epoch'])
if not {'year','month','sin_doy','cos_doy','sin_hour','cos_hour'}.issubset(d.columns):
 d['year']=d.epoch.dt.year.astype(int);d['month']=d.epoch.dt.month.astype(int);doy=d.epoch.dt.dayofyear;hour=d.epoch.dt.hour+d.epoch.dt.minute/60;d['sin_doy']=np.sin(2*np.pi*doy/365);d['cos_doy']=np.cos(2*np.pi*doy/365);d['sin_hour']=np.sin(2*np.pi*hour/24);d['cos_hour']=np.cos(2*np.pi*hour/24)
missing=set(pipeline.FEATURES)-set(d.columns)
if missing:raise RuntimeError(f'GNSS feature preflight failed; missing={sorted(missing)}')
d[['Flag','month']]=d[['Flag','month']].astype(int)
if not np.isfinite(d[pipeline.NUM].to_numpy(float)).all():raise RuntimeError('GNSS feature preflight failed: non-finite numeric features')
for season,months in [('winter',{11,12,1,2,3,4}),('summer',{5,6,7,8,9,10})]:
 ix=d.month.isin(months);root=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'final_station_heldout_models'))/season;meta=json.loads((root/f'metadata_{season}.json').read_text());m=CatBoostRegressor();m.load_model(root/f'catboost_{season}.cbm');sc=joblib.load(root/f'scaler_{season}.joblib');eligible=ix&(d.height<=meta['height_max_m']);x=d.loc[eligible,pipeline.FEATURES].copy();x[pipeline.NUM]=sc.transform(x[pipeline.NUM]);d.loc[eligible,'pred_bias']=m.predict(x)*meta['y_std']+meta['y_mean'];d.loc[ix,'season_model']=season;d.loc[ix,'model_height_eligible']=d.loc[ix,'height']<=meta['height_max_m']
d['ml_iwv']=d.era5_iwv+d.pred_bias;out=DESIGN/'primary98_gnss_ml_inference_202412_202511.csv';d.to_csv(out,index=False)
audit=d.groupby(['site','radiosonde_source','radiosonde'],as_index=False).agg(rows=('epoch','size'),eligible=('model_height_eligible','sum'),height=('height','first'),flag=('Flag','first'),ml_iwv_mean=('ml_iwv','mean'));audit.to_csv(DESIGN/'primary98_gnss_ml_inference_audit.csv',index=False)
paired=pd.read_csv(DESIGN/'primary98_rs_gnss_iwv_pairs_without_ml.csv',dtype={'gnss':str},parse_dates=['ngl_epoch','rs_epoch']);vals=[]
for q in paired.itertuples(index=False):
 g=d[d.site==q.gnss].sort_values('epoch');x=g.epoch.to_numpy(dtype='datetime64[ns]').astype('int64');xi=np.datetime64(q.ngl_epoch,'ns').astype('int64');vals.append(float(np.interp(xi,x,g.ml_iwv.to_numpy(float))) if g.ml_iwv.notna().all() else np.nan)
paired['ml_iwv_at_gnss_mm']=vals;paired.to_csv(DESIGN/'primary98_rs_gnss_iwv_pairs_with_ml.csv',index=False)
print(f'COMPLETE rows={len(d)} stations={d.site.nunique()} eligible_rows={d.pred_bias.notna().sum()} out={out}')
