from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score

HERE=Path(__file__).resolve().parent;D=HERE/'igra_ngl_validation_design'
d=pd.read_csv(D/'primary98_rs_gnss_iwv_pairs_with_ml.csv',parse_dates=['rs_epoch','ngl_epoch'])
d=d[(d.status=='PASS')&d.ml_iwv_at_gnss_mm.notna()].copy();d['season']=np.where(d.ngl_epoch.dt.month.isin([5,6,7,8,9,10]),'summer','winter')
products={'ERA5':'era5_iwv_at_gnss_mm','VMF3':'vmf3_iwv_at_gnss_mm','ML':'ml_iwv_at_gnss_mm','Nearby_RS':'rs_iwv_mm'}
def one(g,scope,label):
 rows=[];y=g.gnss_iwv_mm.to_numpy(float)
 for name,col in products.items():
  x=g[col].to_numpy(float);rows.append({'scope':scope,'group':label,'product':name,'n':len(g),'mbe_mm':float(np.mean(x-y)),'mae_mm':float(mean_absolute_error(y,x)),'rmse_mm':float(np.sqrt(mean_squared_error(y,x))),'correlation':float(np.corrcoef(y,x)[0,1]),'r2':float(r2_score(y,x))})
 return rows
rows=one(d,'overall','ALL')
for season,g in d.groupby('season'):rows+=one(g,'season',season)
for group,g in d.groupby('group'):rows+=one(g,'pair_class',group)
summary=pd.DataFrame(rows);summary.to_csv(D/'primary98_final_product_metrics.csv',index=False)
station=[]
for keys,g in d.groupby(['radiosonde_source','radiosonde','gnss','group']):
 for r in one(g,'pair',keys[3]):r.update({'radiosonde_source':keys[0],'radiosonde':keys[1],'gnss':keys[2]});station.append(r)
pd.DataFrame(station).to_csv(D/'primary98_final_product_metrics_by_pair.csv',index=False)
o=summary[(summary.scope=='overall')].set_index('product');imp=pd.DataFrame([{'comparison':'ML_vs_Nearby_RS','rmse_reduction_pct':100*(o.loc['Nearby_RS','rmse_mm']-o.loc['ML','rmse_mm'])/o.loc['Nearby_RS','rmse_mm'],'mae_reduction_pct':100*(o.loc['Nearby_RS','mae_mm']-o.loc['ML','mae_mm'])/o.loc['Nearby_RS','mae_mm'],'correlation_change':o.loc['ML','correlation']-o.loc['Nearby_RS','correlation']},{'comparison':'ML_vs_ERA5','rmse_reduction_pct':100*(o.loc['ERA5','rmse_mm']-o.loc['ML','rmse_mm'])/o.loc['ERA5','rmse_mm'],'mae_reduction_pct':100*(o.loc['ERA5','mae_mm']-o.loc['ML','mae_mm'])/o.loc['ERA5','mae_mm'],'correlation_change':o.loc['ML','correlation']-o.loc['ERA5','correlation']}]);imp.to_csv(D/'primary98_final_ml_improvements.csv',index=False)
pair_count=d.groupby(['radiosonde_source','radiosonde','gnss']).ngroups
print('=== OVERALL ===');print(summary[summary.scope=='overall'].to_string(index=False));print('=== ML IMPROVEMENTS ===');print(imp.to_string(index=False));print(f'FINAL EVALUATION COMPLETE rows={len(d)} pairs={pair_count}')
