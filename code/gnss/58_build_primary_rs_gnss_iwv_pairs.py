import os
from pathlib import Path
import os
import datetime as dt,gzip,zipfile
import numpy as np,pandas as pd

HERE=Path(__file__).resolve().parent;DESIGN=HERE/'igra_ngl_validation_design';ROOT=Path(os.environ.get('ERA5_IWV_ROOT', '.'))
def decode(d):
 doy=np.rint(np.mod(np.arctan2(d.sin_doy,d.cos_doy),2*np.pi)*365/(2*np.pi)).astype(int);doy=np.where(doy==0,365,doy);hour=np.mod(np.arctan2(d.sin_hour,d.cos_hour),2*np.pi)*24/(2*np.pi);return pd.to_datetime(d.year.astype(int).astype(str)+'-'+pd.Series(doy,index=d.index).astype(str).str.zfill(3),format='%Y-%j')+pd.to_timedelta(hour,unit='h')
def load_rs(folder,source):
 out=[]
 for p in sorted(Path(folder).glob('TRAIN_dataset_*.xlsx')):
  d=pd.read_excel(p,usecols=lambda c:c in {'year','sin_doy','cos_doy','sin_hour','cos_hour','era5_iwv','IWV_bias'});d['rs_epoch']=decode(d);d['rs_iwv_mm']=d.era5_iwv+d.IWV_bias;d['radiosonde']=p.stem.removeprefix('TRAIN_dataset_');d['radiosonde_source']=source;out.append(d[['radiosonde_source','radiosonde','rs_epoch','rs_iwv_mm']])
 return pd.concat(out,ignore_index=True)
def ep(token):
 yy,doy,sec=(int(float(x)) for x in token.split(':'));year=1900+yy if yy>=80 else 2000+yy;return pd.Timestamp(dt.datetime.strptime(f'{year} {doy}','%Y %j')+dt.timedelta(seconds=sec))
def parse(blob):
 text=gzip.decompress(blob).decode('latin-1',errors='replace');inside=False;head=None;out=[]
 for raw in text.splitlines():
  s=raw.strip()
  if s.startswith('+TROP/SOLUTION'):inside=True;continue
  if s.startswith('-TROP/SOLUTION'):break
  if not inside or not s:continue
  if s.startswith('*'):head=s.lstrip('*').split();continue
  if s[0] in '+-' or head is None:continue
  f=s.split();u=[x.upper().strip('_') for x in head]
  try:ei=next(i for i,x in enumerate(u) if 'EPOCH' in x);zi=next(i for i,x in enumerate(u) if x in {'TROTOT','ZTD','TOTZTD'});t=ep(f[ei]);z=float(f[zi]);z=z/1000 if abs(z)>10 else z
  except:continue
  if 1<z<4:out.append((t,z))
 return out
def load_ngl(path):
 a=[]
 with zipfile.ZipFile(path) as z:
  for n in z.namelist():
   if n.lower().endswith('.trop.gz'):a+=parse(z.read(n))
 d=pd.DataFrame(a,columns=['ngl_epoch','ngl_ztd_m']).drop_duplicates('ngl_epoch').sort_values('ngl_epoch');return d[(d.ngl_epoch>=pd.Timestamp('2024-12-01'))&(d.ngl_epoch<pd.Timestamp('2025-12-01'))]
def at(g,t,col):
 x=g.epoch.to_numpy(dtype='datetime64[ns]').astype('int64');xi=np.datetime64(t,'ns').astype('int64');return float(np.interp(xi,x,g[col].to_numpy(float)))
pairs=pd.read_csv(DESIGN/'radiosonde_ngl_one_primary_gnss_per_radiosonde.csv',dtype={'gnss':str,'radiosonde':str})
rs=pd.concat([load_rs(ROOT/'Training_data2_recomputed_igra','igra'),load_rs(ROOT/'Training_data2_fixed'/'uow','uow')],ignore_index=True);rs=rs[(rs.rs_epoch>=pd.Timestamp('2024-12-01'))&(rs.rs_epoch<pd.Timestamp('2025-12-01'))]
feature_name=os.getenv('GNSS_FEATURE_FILE','primary98_gnss_features_202412_202511.csv');output_name=os.getenv('PAIR_OUTPUT_FILE','primary98_rs_gnss_iwv_pairs_without_ml.csv')
features=pd.read_csv(DESIGN/feature_name,dtype={'site':str},parse_dates=['epoch']);rows=[];audit=[]
for k,r in enumerate(pairs.itertuples(index=False),1):
 g=features[features.site==r.gnss].sort_values('epoch');target=rs[(rs.radiosonde_source==r.radiosonde_source)&(rs.radiosonde==r.radiosonde)].sort_values('rs_epoch').copy();target['rs_epoch']=pd.to_datetime(target['rs_epoch']).astype('datetime64[ns]');target=target[(target.rs_epoch>=g.epoch.min())&(target.rs_epoch<=g.epoch.max())];paths=[DESIGN/'ngl_trop_cache'/f'{r.gnss}.{y}.trop.zip' for y in (2024,2025)]
 if any(not p.exists() for p in paths):raise RuntimeError(f'Missing NGL archive for {r.gnss}')
 ng=pd.concat([load_ngl(p) for p in paths]).drop_duplicates('ngl_epoch').sort_values('ngl_epoch');ng['ngl_epoch']=pd.to_datetime(ng['ngl_epoch']).astype('datetime64[ns]');m=pd.merge_asof(target,ng,left_on='rs_epoch',right_on='ngl_epoch',direction='nearest',tolerance=pd.Timedelta('90min'));ok=0
 for q in m.dropna(subset=['ngl_epoch']).itertuples(index=False):
  pres=at(g,q.ngl_epoch,'surface_pressure');temp=at(g,q.ngl_epoch,'surface_temp');tm=at(g,q.ngl_epoch,'era5_tm_k');era_iwv=at(g,q.ngl_epoch,'era5_iwv');vmf_iwv=at(g,q.ngl_epoch,'vmf3_iwv');den=1-.00266*np.cos(2*np.deg2rad(r.gnss_lat))-.00000028*r.gnss_height;zhd=.0022768*pres/den;zwd=q.ngl_ztd_m-zhd;pi=1e8/(1000*461.5*(22.1+373900/tm));gnss_iwv=zwd*1000*pi;status='PASS' if 0<zwd<1 and 0<gnss_iwv<100 and 300<pres<1100 and 180<tm<330 else 'PHYSICAL_QC_FAIL';ok+=status=='PASS';rows.append({'group':r.group,'radiosonde_source':r.radiosonde_source,'radiosonde':r.radiosonde,'gnss':r.gnss,'rs_epoch':q.rs_epoch,'ngl_epoch':q.ngl_epoch,'time_offset_min':(q.ngl_epoch-q.rs_epoch).total_seconds()/60,'rs_iwv_mm':q.rs_iwv_mm,'gnss_iwv_mm':gnss_iwv,'era5_iwv_at_gnss_mm':era_iwv,'vmf3_iwv_at_gnss_mm':vmf_iwv,'ngl_ztd_m':q.ngl_ztd_m,'saastamoinen_zhd_m':zhd,'ngl_zwd_m':zwd,'distance_km':r.distance_km,'height_difference_m':r.height_difference_m,'status':status})
 audit.append({'radiosonde_source':r.radiosonde_source,'radiosonde':r.radiosonde,'gnss':r.gnss,'rs_rows':len(target),'ngl_rows':len(ng),'matched':int(m.ngl_epoch.notna().sum()),'physical_pass':ok});print(f'[{k}/{len(pairs)}] {r.radiosonde_source}:{r.radiosonde}-{r.gnss} pass={ok}')
out=pd.DataFrame(rows);out.to_csv(DESIGN/output_name,index=False);pd.DataFrame(audit).to_csv(DESIGN/output_name.replace('.csv','_coverage.csv'),index=False);print(f'RS-GNSS PAIRING COMPLETE rows={len(out)} pass={(out.status=="PASS").sum()}')
