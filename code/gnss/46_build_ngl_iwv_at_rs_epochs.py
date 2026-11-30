"""Download NGL ZTD and derive IWV using ERA5-pressure Saastamoinen ZHD."""
import os
from pathlib import Path
import argparse,datetime as dt,gzip,json,shutil,urllib.request,zipfile
import numpy as np,pandas as pd

def epoch(token):
 yy,doy,sec=(int(float(x)) for x in token.split(':'));year=1900+yy if yy>=80 else 2000+yy
 return pd.Timestamp(dt.datetime.strptime(f'{year} {doy}','%Y %j')+dt.timedelta(seconds=sec))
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
  try:ei=next(i for i,x in enumerate(u) if 'EPOCH' in x);zi=next(i for i,x in enumerate(u) if x in {'TROTOT','ZTD','TOTZTD'});t=epoch(f[ei]);z=float(f[zi]);z=z/1000 if abs(z)>10 else z
  except:continue
  if 1<z<4:out.append((t,z))
 return out
def get(url,path):
 if path.exists() and path.stat().st_size>0:
  try:
   with zipfile.ZipFile(path) as z:z.testzip();return
  except:path.unlink()
 req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 atmospheric validation'});part=path.with_suffix('.part')
 with urllib.request.urlopen(req,timeout=300) as r,part.open('wb') as f:shutil.copyfileobj(r,f,1024*1024)
 with zipfile.ZipFile(part) as z:
  if z.testzip() is not None:raise RuntimeError(f'CRC failed {url}')
 part.replace(path)
def load_zip(path,start,end):
 a=[]
 with zipfile.ZipFile(path) as z:
  for n in z.namelist():
   if n.lower().endswith('.trop.gz'):a+=parse(z.read(n))
 d=pd.DataFrame(a,columns=['ngl_epoch','ngl_ztd_m']).drop_duplicates('ngl_epoch').sort_values('ngl_epoch');return d[(d.ngl_epoch>=start)&(d.ngl_epoch<end)]
def main():
 ap=argparse.ArgumentParser();h=Path(__file__).resolve().parent;design=h/'igra_ngl_validation_design';ap.add_argument('--pairs',type=Path,default=design/'igra_ngl_all_eligible_pairs.csv');ap.add_argument('--rs',type=Path,default=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'RS_iwv_igra_recomputed', 'igra_rs_iwv_profiles.csv')));ap.add_argument('--era5-cache',type=Path,default=design/'era5_candidate_cache');ap.add_argument('--ngl-cache',type=Path,default=design/'ngl_trop_cache');ap.add_argument('--out',type=Path,default=design/'ngl_iwv_at_rs_epochs.csv');a=ap.parse_args();a.ngl_cache.mkdir(parents=True,exist_ok=True)
 pairs=pd.read_csv(a.pairs,dtype={'gnss':str,'igra':str}).drop_duplicates('gnss');rs=pd.read_csv(a.rs,dtype={'station':str},parse_dates=['epoch']);rs=rs[rs.epoch.between('2024-12-01','2025-11-30 23:59:59')]
 files=sorted(a.era5_cache.glob('ERA5_*.csv'));expected=len(pd.date_range('2024-12-01','2025-12-01',freq='6h',inclusive='left'))
 if len(files)!=expected:raise RuntimeError(f'ERA5 candidate cache incomplete {len(files)}/{expected}')
 era=pd.concat((pd.read_csv(x,dtype={'station_key':str},parse_dates=['epoch']) for x in files),ignore_index=True).set_index(['station_key','epoch']).sort_index();rows=[];audit=[]
 for k,r in enumerate(pairs.itertuples(index=False),1):
  paths=[]
  for y,url in [(2024,r.ngl_2024_url),(2025,r.ngl_2025_url)]:p=a.ngl_cache/f'{r.gnss}.{y}.trop.zip';get(url,p);paths.append(p)
  ng=pd.concat([load_zip(x,pd.Timestamp('2024-12-01'),pd.Timestamp('2025-12-01')) for x in paths]).drop_duplicates('ngl_epoch').sort_values('ngl_epoch');target=rs[rs.station==r.igra][['station','epoch','iwv_mm']].sort_values('epoch')
  m=pd.merge_asof(target,ng,left_on='epoch',right_on='ngl_epoch',direction='nearest',tolerance=pd.Timedelta('90min'));ok=0
  for q in m.dropna(subset=['ngl_epoch']).itertuples(index=False):
   lo=q.ngl_epoch.floor('6h');hi=lo if q.ngl_epoch==lo else lo+pd.Timedelta('6h');key=f'ngl::{r.gnss}'
   try:e0=era.loc[(key,lo)];e1=era.loc[(key,hi)]
   except KeyError:continue
   w=0 if hi==lo else (q.ngl_epoch-lo)/(hi-lo);pres=float(e0.surface_pressure+w*(e1.surface_pressure-e0.surface_pressure));temp=float(e0.surface_temp+w*(e1.surface_temp-e0.surface_temp));tm=float(e0.era5_tm_k+w*(e1.era5_tm_k-e0.era5_tm_k));den=1-.00266*np.cos(2*np.deg2rad(r.gnss_lat))-.00000028*r.gnss_height;zhd=.0022768*pres/den;zwd=q.ngl_ztd_m-zhd;pi=1e8/(1000*461.5*(22.1+373900/tm));iwv=zwd*1000*pi;status='PASS' if 0<zwd<1 and 0<iwv<100 and 300<pres<1100 and 180<tm<330 else 'PHYSICAL_QC_FAIL';ok+=status=='PASS';rows.append({'group':r.group,'igra':r.igra,'gnss':r.gnss,'rs_epoch':q.epoch,'ngl_epoch':q.ngl_epoch,'time_offset_min':(q.ngl_epoch-q.epoch).total_seconds()/60,'nearby_rs_iwv_mm':q.iwv_mm,'ngl_ztd_m':q.ngl_ztd_m,'era5_station_pressure_hpa':pres,'era5_station_temp_c':temp,'era5_tm_k':tm,'saastamoinen_zhd_m':zhd,'ngl_zwd_m':zwd,'ngl_iwv_mm':iwv,'distance_km':r.distance_km,'height_difference_m':r.height_difference_m,'status':status})
  audit.append({'igra':r.igra,'gnss':r.gnss,'rs_profiles':len(target),'ngl_epochs':len(ng),'matched_within_90min':int(m.ngl_epoch.notna().sum()),'physical_pass':ok});print(f'[{k}/{len(pairs)}] {r.igra}-{r.gnss} pass={ok}')
 out=pd.DataFrame(rows);out.to_csv(a.out,index=False);pd.DataFrame(audit).to_csv(a.out.with_name('ngl_iwv_pair_coverage.csv'),index=False);summary={'pairs':len(pairs),'rows':len(out),'physical_pass':int((out.status=='PASS').sum()),'method':'NGL_ZTD_minus_Saastamoinen_ZHD_using_height_adjusted_ERA5_pressure','test_period':'2024-12-01/2025-11-30'};a.out.with_name('ngl_iwv_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
