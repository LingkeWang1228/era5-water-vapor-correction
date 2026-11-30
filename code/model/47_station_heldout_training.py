"""Station-held-out CatBoost training, cached tuning, final all-station fit and inference."""
import os
from pathlib import Path
import json,time
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.preprocessing import StandardScaler
import joblib

FEATURES=['sin_doy','cos_doy','sin_hour','cos_hour','era5_iwv','vmf3_iwv','surface_temp','surface_pressure','latitude','longitude','height','thick_low','thick_mid','thick_high','tropopause','lapse_low','lapse_mid','lapse_high','Flag','month']
CAT=['Flag','month'];ROOT=Path(os.environ.get('ERA5_IWV_ROOT', '.'))
NUM=['era5_iwv','vmf3_iwv','surface_temp','surface_pressure','latitude','longitude','height']
DEFAULTS={
 'summer':{'iterations':2151,'depth':7,'learning_rate':0.022527282595936542,'l2_leaf_reg':5.7785119759133625,'subsample':0.5868495285571763,'bagging_temperature':4.106263542335212},
 'winter':{'iterations':1558,'depth':8,'learning_rate':0.020248905121436324,'l2_leaf_reg':2.8394520113341946,'subsample':0.7701099160213266,'bagging_temperature':3.8647081059032944}}

def decode_epoch(d):
 doy=np.rint(np.mod(np.arctan2(d.sin_doy,d.cos_doy),2*np.pi)*365/(2*np.pi)).astype(int);doy=np.where(doy==0,365,doy);hour=np.mod(np.arctan2(d.sin_hour,d.cos_hour),2*np.pi)*24/(2*np.pi)
 return pd.to_datetime(d.year.astype(int).astype(str)+'-'+pd.Series(doy,index=d.index).astype(str).str.zfill(3),format='%Y-%j')+pd.to_timedelta(hour,unit='h')

def catalog():
 frames=[]
 for source,name in [('igra','igra2_europe_2021_2025.xlsx'),('uow','rs_list.xlsx')]:
  x=pd.read_excel(ROOT/name,dtype={'ID':str});x['source']=source;x['station']=x.ID.astype(str).str.strip();frames.append(x[['source','station','Flag']])
 return pd.concat(frames).drop_duplicates(['source','station'])

def load_one(folder,source):
 rows=[]
 for p in sorted(Path(folder).glob('TRAIN_dataset_*.xlsx')):
  x=pd.read_excel(p);x['station']=p.stem.removeprefix('TRAIN_dataset_');x['source']=source;rows.append(x)
 if not rows:raise FileNotFoundError(f'No TRAIN_dataset_*.xlsx in {folder}')
 return pd.concat(rows,ignore_index=True)

def deduplicate_physical_epochs(d):
 """Keep one radiosonde observation per physical station and launch epoch."""
 before=len(d)
 d=(d.sort_values(['station_group','epoch'],kind='stable')
      .drop_duplicates(['station_group','epoch'],keep='first').copy())
 d.attrs['dedup_rows_before']=before
 d.attrs['dedup_rows_after']=len(d)
 d.attrs['dedup_rows_removed']=before-len(d)
 return d

def load_data(igra_dir,uow_dir,season,target_limit,period='train'):
 d=pd.concat([load_one(igra_dir,'igra'),load_one(uow_dir,'uow')],ignore_index=True)
 c=catalog().rename(columns={'Flag':'Flag_catalog'});d=d.merge(c,on=['source','station'],how='left',validate='many_to_one')
 if 'Flag' in d:
  existing=pd.to_numeric(d.Flag,errors='coerce');mapped=pd.to_numeric(d.Flag_catalog,errors='coerce');conflict=existing.notna()&mapped.notna()&(existing!=mapped)
  if conflict.any():raise RuntimeError(f'Embedded Flag conflicts with station catalog in {int(conflict.sum())} rows')
  d['Flag']=existing.fillna(mapped)
 else:d['Flag']=d.Flag_catalog
 d=d.drop(columns=['Flag_catalog']);d['epoch']=decode_epoch(d);d['month']=d.epoch.dt.month
 months=set(range(5,11)) if season=='summer' else {11,12,1,2,3,4}
 if period=='train':time_mask=d.epoch<pd.Timestamp('2024-12-01')
 elif period=='test':time_mask=(d.epoch>=pd.Timestamp('2024-12-01'))&(d.epoch<pd.Timestamp('2025-12-01'))
 else:raise ValueError(f'Unknown period: {period}')
 d=d[time_mask&d.month.isin(months)].copy();d=d[d.IWV_bias.abs()<=target_limit]
 for c in FEATURES+['IWV_bias']:d[c]=pd.to_numeric(d[c],errors='coerce')
 d=d.dropna(subset=FEATURES+['IWV_bias','station']);d[['Flag','month']]=d[['Flag','month']].astype(int);d['station_group']=d.source+'::'+d.station
 d=deduplicate_physical_epochs(d)
 if d.station_group.nunique()<5:raise RuntimeError('Fewer than five training stations')
 return d

def model(params,verbose=False):return CatBoostRegressor(**params,loss_function='RMSE',eval_metric='RMSE',random_seed=42,verbose=100 if verbose else 0,allow_writing_files=False)
def scaled(train,other):
 s=StandardScaler();a=train[FEATURES].copy();b=other[FEATURES].copy();a[NUM]=s.fit_transform(a[NUM]);b[NUM]=s.transform(b[NUM]);return a,b,s
def metrics(y,p):
 r=np.corrcoef(y,p)[0,1] if len(y)>2 and np.std(y)>0 and np.std(p)>0 else np.nan
 return {'n':len(y),'rmse':float(np.sqrt(mean_squared_error(y,p))),'mae':float(mean_absolute_error(y,p)),'mbe':float(np.mean(p-y)),'correlation':float(r),'r2':float(r2_score(y,p))}

def add_predictions(d,pred):
 r=d.copy()
 r['pred_bias']=np.asarray(pred);r['rs_iwv']=r.era5_iwv+r.IWV_bias;r['ml_iwv']=r.era5_iwv+r.pred_bias;r['corrected_iwv']=r.ml_iwv;r['iwv_corrected']=r.ml_iwv;r['original_iwv']=r.rs_iwv
 return r

def comparison_metrics(r,scope):
 rows=[]
 for product,column in [('ERA5','era5_iwv'),('VMF3','vmf3_iwv'),('ML_corrected','ml_iwv')]:
  rows.append({'scope':scope,'product':product,**metrics(r.rs_iwv,r[column])})
 return pd.DataFrame(rows)

def station_comparison_metrics(r,scope):
 rows=[]
 for key,g in r.groupby('station_group'):
  for product,column in [('ERA5','era5_iwv'),('VMF3','vmf3_iwv'),('ML_corrected','ml_iwv')]:
   rows.append({'scope':scope,'station_group':key,'source':g.source.iloc[0],'station':g.station.iloc[0],'product':product,**metrics(g.rs_iwv,g[column])})
 return pd.DataFrame(rows)

def tune(d,n_trials,n_splits):
 import optuna
 X=d[FEATURES];y=d.IWV_bias;groups=d.station_group;ym,ys=y.mean(),y.std();yn=(y-ym)/ys;folds=list(GroupKFold(n_splits=n_splits).split(X,yn,groups))
 def objective(t):
  p={'iterations':t.suggest_int('iterations',1000,2500),'depth':t.suggest_int('depth',3,8),'learning_rate':t.suggest_float('learning_rate',.01,.1,log=True),'l2_leaf_reg':t.suggest_float('l2_leaf_reg',1,10),'subsample':t.suggest_float('subsample',.5,1),'bagging_temperature':t.suggest_float('bagging_temperature',0,5)};scores=[]
  for tr,va in folds:
   xtr,xva,_=scaled(d.iloc[tr],d.iloc[va]);m=model(p);m.fit(xtr,yn.iloc[tr],cat_features=CAT);pred=m.predict(xva)*ys+ym;scores.append(np.sqrt(mean_squared_error(y.iloc[va],pred)))
  return float(np.mean(scores))
 study=optuna.create_study(direction='minimize');study.optimize(objective,n_trials=n_trials);return study.best_params,study.best_value

def split_stations(d,fraction=.2):
 rng=np.random.default_rng(42);held=[]
 for source,g in d[['source','station_group']].drop_duplicates().groupby('source'):
  sites=np.array(sorted(g.station_group));held.extend(rng.choice(sites,size=max(1,int(round(len(sites)*fraction))),replace=False))
 mask=d.station_group.isin(held);return d[~mask].copy(),d[mask].copy(),sorted(held)

def heldout(development,test,params,out):
 y=development.IWV_bias;ym,ys=y.mean(),y.std();xdev,xtest,_=scaled(development,test);m=model(params);m.fit(xdev,(y-ym)/ys,cat_features=CAT);pred=m.predict(xtest)*ys+ym
 r=add_predictions(test,pred);r.to_csv(out/'station_heldout_predictions.csv',index=False)
 station_comparison_metrics(r,'station_heldout').to_csv(out/'station_heldout_product_metrics_by_station.csv',index=False)
 comp=comparison_metrics(r,'station_heldout');comp.to_csv(out/'station_heldout_product_comparison.csv',index=False)
 bias=metrics(r.IWV_bias,r.pred_bias);pd.DataFrame([{'scope':'station_heldout',**bias}]).to_csv(out/'station_heldout_bias_metrics.csv',index=False)
 ml=comp[comp['product']=='ML_corrected'].iloc[0].drop(labels=['scope','product']).to_dict()
 pd.DataFrame([ml]).to_csv(out/'station_heldout_overall_metrics.csv',index=False)
 return ml,bias

def train_pipeline(season,igra_dir=ROOT/'Training_data2_recomputed_igra',uow_dir=ROOT/'Training_data2_fixed'/'uow',output_root=ROOT/'final_station_heldout_models',force_retune=False,n_trials=40,n_splits=3,target_limit=None):
 if season not in ('summer','winter'):raise ValueError(season)
 target_limit=target_limit or (20 if season=='summer' else 15);out=Path(output_root)/season;out.mkdir(parents=True,exist_ok=True);d=load_data(igra_dir,uow_dir,season,target_limit,'train');independent=load_data(igra_dir,uow_dir,season,target_limit,'test');development,test,held_sites=split_stations(d);param_file=out/'best_params.json'
 if param_file.exists() and not force_retune:params=json.loads(param_file.read_text());source='cached_json'
 elif force_retune:
  params,best=tune(development,n_trials,n_splits);param_file.write_text(json.dumps(params,indent=2));source=f'new_development_station_group_cv_rmse={best:.6f}'
 else:params=DEFAULTS[season];param_file.write_text(json.dumps(params,indent=2));source='migrated_previous_notebook_best_params'
 print(f'{season}: parameters={source}');held_iwv,held_bias=heldout(development,test,params,out);y=d.IWV_bias;ym,ys=float(y.mean()),float(y.std());scaler=StandardScaler();xall=d[FEATURES].copy();xall[NUM]=scaler.fit_transform(xall[NUM]);final=model(params,True);final.fit(xall,(y-ym)/ys,cat_features=CAT);final.save_model(out/f'catboost_{season}.cbm');joblib.dump(scaler,out/f'scaler_{season}.joblib')
 train_pred=final.predict(xall)*ys+ym;train_result=add_predictions(d,train_pred);train_result.to_csv(out/'training_predictions.csv',index=False)
 xt=independent[FEATURES].copy();xt[NUM]=scaler.transform(xt[NUM]);test_pred=final.predict(xt)*ys+ym;test_result=add_predictions(independent,test_pred);test_result.to_csv(out/'independent_temporal_test_predictions.csv',index=False)
 train_comp=comparison_metrics(train_result,'training_in_sample');test_comp=comparison_metrics(test_result,'independent_temporal_test');held_comp=pd.read_csv(out/'station_heldout_product_comparison.csv')
 all_comp=pd.concat([train_comp,held_comp,test_comp],ignore_index=True);all_comp.to_csv(out/'all_scope_product_comparison.csv',index=False)
 station_comparison_metrics(test_result,'independent_temporal_test').to_csv(out/'independent_temporal_test_metrics_by_station.csv',index=False)
 bias_rows=[{'scope':'training_in_sample',**metrics(train_result.IWV_bias,train_result.pred_bias)},{'scope':'station_heldout',**held_bias},{'scope':'independent_temporal_test',**metrics(test_result.IWV_bias,test_result.pred_bias)}]
 pd.DataFrame(bias_rows).to_csv(out/'all_scope_bias_prediction_metrics.csv',index=False)
 bounds={c:{'min':float(d[c].min()),'max':float(d[c].max())} for c in FEATURES if c not in CAT};meta={'season':season,'features':FEATURES,'cat_features':CAT,'target':'IWV_bias_RS_minus_ERA5','final_product_formula':'ML_IWV=ERA5_IWV+predicted_IWV_bias','training_cutoff_exclusive':'2024-12-01','independent_test_start':'2024-12-01','independent_test_end_exclusive':'2025-12-01','deduplication_key':'physical_station_key+launch_epoch','deduplication_keep':'first_stable_record','training_rows':len(d),'independent_test_rows':len(independent),'training_stations':int(d.station_group.nunique()),'independent_test_stations':int(independent.station_group.nunique()),'development_stations':int(development.station_group.nunique()),'strictly_heldout_stations':held_sites,'strictly_heldout_station_count':len(held_sites),'heldout_fraction':.2,'target_limit_mm':target_limit,'y_mean':ym,'y_std':ys,'best_params':params,'parameter_source':source,'station_heldout_iwv_metrics':held_iwv,'station_heldout_bias_metrics':held_bias,'feature_stats':bounds,'height_max_m':bounds['height']['max'],'final_fit_uses_all_training_stations_after_heldout_evaluation':True,'independent_test_period_used_in_training':False}
 (out/f'metadata_{season}.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');print(all_comp.to_string(index=False));print(pd.DataFrame(bias_rows).to_string(index=False));print(json.dumps(meta,indent=2));return meta

def infer_folder(season,input_dir,output_dir,model_root=ROOT/'final_station_heldout_models'):
 root=Path(model_root)/season;meta=json.loads((root/f'metadata_{season}.json').read_text());m=CatBoostRegressor();m.load_model(root/f'catboost_{season}.cbm');scaler=joblib.load(root/f'scaler_{season}.joblib');out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
 for p in sorted(Path(input_dir).glob('*')):
  if p.suffix.lower() not in ('.xlsx','.csv'):continue
  d=pd.read_excel(p) if p.suffix.lower()=='.xlsx' else pd.read_csv(p);missing=set(FEATURES)-set(d)
  if missing:raise ValueError(f'{p.name}: missing {sorted(missing)}')
  d[['Flag','month']]=d[['Flag','month']].astype(int);eligible=d.height<=meta['height_max_m'];d['model_height_eligible']=eligible;d['pred_bias']=np.nan;x=d.loc[eligible,FEATURES].copy();x[NUM]=scaler.transform(x[NUM]);d.loc[eligible,'pred_bias']=m.predict(x)*meta['y_std']+meta['y_mean'];d['corrected_iwv']=d.era5_iwv+d.pred_bias
  target=out/p.name;(d.to_excel(target,index=False) if p.suffix.lower()=='.xlsx' else d.to_csv(target,index=False));print(f'inference {p.name}: eligible={eligible.sum()}/{len(d)}')
