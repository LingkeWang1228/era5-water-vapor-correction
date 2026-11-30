"""Recompute IGRA radiosonde IWV from fixed-width moist profiles."""
import os
from pathlib import Path
from zipfile import ZipFile
from datetime import datetime, timedelta
import argparse, json
import numpy as np
import pandas as pd

EPS=0.62198; G=9.80665

def num(s,a,b,scale=1.):
 try:
  x=float(s[a:b].strip())*scale
  return np.nan if x in (-9999,-8888,-99999,-88888) else x
 except: return np.nan

def hdr(s):
 if not s.startswith('#') or len(s)<36:return None
 try:return datetime(int(s[13:17]),int(s[18:20]),int(s[21:23]),int(s[24:26])),int(s[32:36]),s[27:31].strip()
 except:return None

def release_epoch(nominal,token):
 if len(token)!=4 or not token.isdigit() or token=='9999':return nominal,False
 hh,mm=int(token[:2]),int(token[2:]);
 if hh>23 or mm>59:return nominal,False
 x=nominal.replace(hour=hh,minute=mm)
 if (x-nominal).total_seconds()>12*3600:x-=timedelta(days=1)
 elif (nominal-x).total_seconds()>12*3600:x+=timedelta(days=1)
 return x,True

def process(zip_path,meta):
 with ZipFile(zip_path) as z:
  names=[n for n in z.namelist() if not n.endswith('/')]
  if len(names)!=1:raise RuntimeError(f'{zip_path.name}: expected one member')
  lines=z.read(names[0]).decode('ascii').splitlines()
 out=[];audit=[];i=0;sid=str(meta.station_key).split('::',1)[1];expected=1013.25*max(0.05,1-2.25577e-5*float(meta.height))**5.2559
 while i<len(lines):
  h=hdr(lines[i])
  if h is None:i+=1;continue
  nominal,nlev,rt=h;block=lines[i+1:i+1+nlev];i+=1+nlev
  ep,used_release=release_epoch(nominal,rt);P=[];Z=[];T=[];Td=[]
  for s in block:
   p=num(s,9,15);z=num(s,16,21);t=num(s,22,27,.1);dp=num(s,34,39,.1)
   if not np.isfinite([p,z,t,dp]).all() or p<=0 or not(-100<t<60) or not(0<=dp<=100):continue
   td=t-dp
   if td < -120 or td>t+.2:continue
   P.append(p);Z.append(z);T.append(t);Td.append(td)
  raw=len(P);status='PASS';iwv=np.nan;pbot=ptop=maxgap=np.nan
  if raw<8:status='REJECT_FEW_MOIST_LEVELS'
  else:
   q=pd.DataFrame({'p':P,'z':Z,'t':T,'td':Td}).sort_values('p',ascending=False).drop_duplicates('p');e=611.2*np.exp(17.67*q.td/(q.td+243.5));q=q[(e>0)&(e<.5*q.p)].copy();q['e']=e[(e>0)&(e<.5*q.p)]
   if len(q)<8:status='REJECT_FEW_VALID_LEVELS'
   else:
    p=q.p.to_numpy();e=q.e.to_numpy();pbot=p[0]/100;ptop=p[-1]/100;maxgap=float(np.max((p[:-1]-p[1:])/100))
    min_bottom=max(500.,.75*expected)
    if pbot<min_bottom:status='REJECT_LOW_LEVEL_COVERAGE'
    elif ptop>300:status='REJECT_UPPER_COVERAGE'
    elif maxgap>250:status='REJECT_VERTICAL_GAP'
    else:
     mix=EPS*e/(p-(1-EPS)*e);iwv=float(np.sum(.5*(mix[:-1]+mix[1:])*(p[:-1]-p[1:]))/G)
     if not(.05<iwv<80):status='REJECT_IWV_RANGE';iwv=np.nan
  base={'station':sid,'station_key':meta.station_key,'epoch_nominal':nominal,'epoch':ep,'release_time_used':used_release,'status':status,'n_declared':nlev,'n_raw_moist':raw,'p_bottom_hpa':pbot,'p_top_hpa':ptop,'max_pressure_gap_hpa':maxgap,'expected_surface_pressure_hpa':expected,'iwv_mm':iwv}
  audit.append(base)
  if status=='PASS':out.append(base)
 return out,audit

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'igra_rs_database', 'filtered_20211101_20251130')));ap.add_argument('--stations',type=Path,default=Path(__file__).resolve().parent/'full_training_rebuild_manifest'/'rebuild_stations.csv');ap.add_argument('--out',type=Path,default=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'RS_iwv_igra_recomputed')));a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 st=pd.read_csv(a.stations,dtype={'site':str});st=st[st.source=='igra'].copy();st['station_key']='igra::'+st.site
 rows=[];aud=[]
 for k,m in enumerate(st.itertuples(index=False),1):
  files=list(a.input.glob(f'{m.site}-data_*.txt.zip'))
  if len(files)!=1:raise RuntimeError(f'{m.site}: expected one filtered ZIP, found {len(files)}')
  x,y=process(files[0],m);rows+=x;aud+=y;print(f'[{k}/{len(st)}] {m.site} pass={len(x)}/{len(y)}')
 prof=pd.DataFrame(rows).sort_values(['station_key','epoch']);audit=pd.DataFrame(aud)
 prof.to_csv(a.out/'igra_rs_iwv_profiles.csv',index=False);audit.to_csv(a.out/'igra_rs_iwv_profile_audit.csv',index=False)
 summ=audit.groupby(['station','status']).size().unstack(fill_value=0);summ['TOTAL']=summ.sum(axis=1);summ['PASS_RATE']=summ.get('PASS',0)/summ.TOTAL;summ.to_csv(a.out/'igra_rs_iwv_station_qc.csv')
 info={'stations':int(prof.station.nunique()),'accepted_profiles':len(prof),'audited_profiles':len(audit),'overall_pass_rate':len(prof)/len(audit)};(a.out/'igra_rs_iwv_summary.json').write_text(json.dumps(info,indent=2),encoding='utf-8');print(json.dumps(info,indent=2))
if __name__=='__main__':main()
