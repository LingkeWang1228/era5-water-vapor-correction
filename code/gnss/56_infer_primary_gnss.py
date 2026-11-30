import os
from pathlib import Path
import sys,json
import numpy as np,pandas as pd

HERE=Path(__file__).resolve().parent;DESIGN=HERE/'igra_ngl_validation_design'
sys.path.insert(0,str(HERE));pipeline=__import__('47_station_heldout_training')

def load_vmf(path):
 d=pd.read_csv(path,sep=r'\s+',comment='!',header=None,names=['lat','lon','ah','aw','zhd','zwd'])
 g=d.pivot(index='lat',columns='lon',values='zwd').sort_index().sort_index(axis=1)
 return g.index.to_numpy(float),g.columns.to_numpy(float),g.to_numpy(float)
def interp(grid,oro,lat,lon,h):
 ys,xs,v=grid;lon=lon%360;i=int(np.clip(np.searchsorted(ys,lat),1,len(ys)-1));j=int(np.clip(np.searchsorted(xs,lon),1,len(xs)-1));y0,y1=ys[i-1:i+1];x0,x1=xs[j-1:j+1];tx=(lon-x0)/(x1-x0);ty=(lat-y0)/(y1-y0);q=v[i-1:i+1,j-1:j+1]*np.exp(-(h-oro[i-1:i+1,j-1:j+1])/2000.);return float((1-ty)*((1-tx)*q[0,0]+tx*q[0,1])+ty*((1-tx)*q[1,0]+tx*q[1,1]))

manifest=pd.read_csv(DESIGN/'primary98_gnss_product_manifest.csv',dtype={'site':str,'radiosonde':str},parse_dates=['epoch'])
cache=DESIGN/'primary98_era5_cache';files=sorted(cache.glob('ERA5_*.csv'))
if len(files)!=manifest.epoch.nunique():raise SystemExit(f'ERA5 CACHE INCOMPLETE {len(files)}/{manifest.epoch.nunique()}')
era=pd.concat((pd.read_csv(p,dtype={'station_key':str,'site':str},parse_dates=['epoch']) for p in files),ignore_index=True)
d=manifest.merge(era.drop(columns=['source','site'],errors='ignore'),on=['station_key','epoch'],how='left',validate='one_to_one')
raw=np.loadtxt(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'orography_ell_1x1'));oro=np.flipud(raw.reshape(180,360));parts=[]
for n,(path,g) in enumerate(d.groupby('vmf3_path',sort=False),1):
 grid=load_vmf(path);q=g.copy();q['vmf3_zwd_m']=[interp(grid,oro,r.latitude,r.longitude,r.height) for r in g.itertuples()];tm=70.2+.72*(q.surface_temp+273.15);pi=1e8/(1000*461.5*(22.1+373900/tm));q['vmf3_iwv']=q.vmf3_zwd_m*1000*pi;parts.append(q)
 if n%100==0:print(f'VMF3 {n}/{d.vmf3_path.nunique()}')
d=pd.concat(parts,ignore_index=True);cats=[]
for source,name in [('igra','igra2_europe_2021_2025.xlsx'),('uow','rs_list.xlsx')]:
 x=pd.read_excel(Path(os.environ.get('ERA5_IWV_ROOT', '.'))/name,dtype={'ID':str});x['radiosonde_source']=source;x['radiosonde']=x.ID.astype(str).str.strip();cats.append(x[['radiosonde_source','radiosonde','Flag']])
d=d.merge(pd.concat(cats),on=['radiosonde_source','radiosonde'],how='left',validate='many_to_one');d['month']=d.epoch.dt.month.astype(int)
for season,months in [('winter',{11,12,1,2,3,4}),('summer',{5,6,7,8,9,10})]:
 ix=d.month.isin(months);root=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'final_station_heldout_models'))/season
 meta=json.loads((root/f'metadata_{season}.json').read_text());from catboost import CatBoostRegressor;import joblib
 m=CatBoostRegressor();m.load_model(root/f'catboost_{season}.cbm');sc=joblib.load(root/f'scaler_{season}.joblib');eligible=ix&(d.height<=meta['height_max_m']);x=d.loc[eligible,pipeline.FEATURES].copy();x[pipeline.NUM]=sc.transform(x[pipeline.NUM]);d.loc[eligible,'pred_bias']=m.predict(x)*meta['y_std']+meta['y_mean'];d.loc[ix,'season_model']=season;d.loc[ix,'model_height_eligible']=d.loc[ix,'height']<=meta['height_max_m']
d['ml_iwv']=d.era5_iwv+d.pred_bias
out=DESIGN/'primary98_gnss_ml_inference_202412_202511.csv';d.to_csv(out,index=False)
audit=d.groupby(['site','radiosonde_source','radiosonde'],as_index=False).agg(rows=('epoch','size'),eligible=('model_height_eligible','sum'),height=('height','first'),flag=('Flag','first'),ml_iwv_mean=('ml_iwv','mean'))
audit.to_csv(DESIGN/'primary98_gnss_ml_inference_audit.csv',index=False)
print(f'COMPLETE rows={len(d)} stations={d.site.nunique()} eligible_rows={d.pred_bias.notna().sum()} out={out}')
