"""Select objective radiosonde--NGL GNSS validation pairs for Dec-2024..Nov-2025."""
from pathlib import Path
import argparse,json,re,urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd

LLH='https://geodesy.unr.edu/NGLStationPages/llh.out'
TROP=('https://geodesy.unr.edu/gps_timeseries/IGS20/trop/{s}/{s}.{y}.trop.zip','https://geodesy.unr.edu/gps_timeseries/trop/{s}/{s}.{y}.trop.zip')

def download(url,path):
 req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 atmospheric validation research'})
 with urllib.request.urlopen(req,timeout=180) as r:path.write_bytes(r.read())

def parse_llh(path):
 rows=[]
 for line in path.read_text(errors='ignore').splitlines():
  t=line.split();sites=[(i,x.upper()) for i,x in enumerate(t) if re.fullmatch(r'[A-Za-z0-9_]{4}',x)]
  if not sites:continue
  for si,site in sites[:1]:
   nums=[]
   for j,x in enumerate(t):
    try:nums.append((j,float(x)))
    except:pass
   cand=[]
   for k in range(len(nums)-2):
    if nums[k+1][0]!=nums[k][0]+1 or nums[k+2][0]!=nums[k][0]+2:continue
    lat,lon,h=nums[k][1],nums[k+1][1],nums[k+2][1]
    if -90<=lat<=90 and -360<=lon<=360 and -1000<=h<=9000:cand.append((lat,lon,h))
   if cand:
    lat,lon,h=cand[-1];rows.append((site,lat,((lon+180)%360)-180,h));break
 d=pd.DataFrame(rows,columns=['gnss','gnss_lat','gnss_lon','gnss_height']).drop_duplicates('gnss')
 if len(d)<1000:raise RuntimeError(f'Failed to parse NGL llh.out robustly: only {len(d)} stations')
 return d

def hav(lat1,lon1,lat2,lon2):
 p1,p2=np.deg2rad(lat1),np.deg2rad(lat2);dp=p2-p1;dl=np.deg2rad(lon2-lon1);a=np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2;return 6371.0088*2*np.arcsin(np.sqrt(a))

def height_limit(model_dir,override):
 if override is not None:return override,'command_line_override'
 vals=[]
 for season in ('winter','summer'):
  p=model_dir/f'metadata_{season}.json'
  if not p.exists():raise FileNotFoundError(f'Missing final model metadata: {p}')
  m=json.loads(p.read_text());vals.append(float((m.get('training_feature_max') or m.get('feature_stats'))['height'] if isinstance((m.get('training_feature_max') or m.get('feature_stats'))['height'],(int,float)) else (m.get('training_feature_max') or m.get('feature_stats'))['height']['max']))
 return min(vals),'minimum_of_winter_and_summer_training_height_max'

def exists(url):
 try:
  req=urllib.request.Request(url,method='HEAD',headers={'User-Agent':'Mozilla/5.0'})
  with urllib.request.urlopen(req,timeout=30) as r:return 200<=r.status<400
 except:return False

def product_check(site):
 for template in TROP:
  u24=template.format(s=site,y=2024);u25=template.format(s=site,y=2025)
  if exists(u24) and exists(u25):return site,True,u24,u25,'IGS20' if '/IGS20/' in template else 'legacy'
 return site,False,'','',''

def main():
 ap=argparse.ArgumentParser();here=Path(__file__).resolve().parent
 ap.add_argument('--stations',type=Path,default=here/'full_training_rebuild_manifest'/'rebuild_stations.csv');ap.add_argument('--model-dir',type=Path);ap.add_argument('--max-model-height',type=float);ap.add_argument('--spatial-only',action='store_true');ap.add_argument('--out',type=Path,default=here/'igra_ngl_validation_design');ap.add_argument('--era-bounds',type=Path,default=here/'era5_domain_bounds.csv');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 if not a.era_bounds.exists():raise FileNotFoundError(f'ERA5 bounds must be extracted from the actual grid: {a.era_bounds}')
 b=pd.read_csv(a.era_bounds).iloc[0];era_lat_min,era_lat_max,era_lon_min,era_lon_max=[float(b[x]) for x in ['lat_min','lat_max','lon_min','lon_max']]
 if a.spatial_only:maxh,hsource=float('inf'),'pending_final_model_height_filter'
 else:
  if a.model_dir is None and a.max_model_height is None:raise ValueError('--model-dir is required unless --spatial-only is used')
  maxh,hsource=height_limit(a.model_dir,a.max_model_height)
 catalog=a.out/'ngl_llh.out'
 if not catalog.exists():download(LLH,catalog)
 gn=parse_llh(catalog);rs=pd.read_csv(a.stations,dtype={'site':str}).rename(columns={'site':'radiosonde','source':'radiosonde_source','latitude':'radiosonde_lat','longitude':'radiosonde_lon','height':'radiosonde_height'})
 rs=rs[rs.radiosonde_source.isin(['igra','uow'])].drop_duplicates(['radiosonde_source','radiosonde'])
 gn=gn[gn.gnss_height<=maxh];gn=gn[gn.gnss_lat.between(era_lat_min,era_lat_max)&gn.gnss_lon.between(era_lon_min,era_lon_max)]
 candidates=[]
 for g in gn.itertuples(index=False):
  dist=hav(g.gnss_lat,g.gnss_lon,rs.radiosonde_lat.to_numpy(),rs.radiosonde_lon.to_numpy())
  for j in np.flatnonzero((dist<=150)&(np.abs(g.gnss_height-rs.radiosonde_height.to_numpy())<=500)):
   r=rs.iloc[j];candidates.append({'gnss':g.gnss,'gnss_lat':g.gnss_lat,'gnss_lon':g.gnss_lon,'gnss_height':g.gnss_height,'radiosonde_source':r.radiosonde_source,'radiosonde':r.radiosonde,'radiosonde_lat':r.radiosonde_lat,'radiosonde_lon':r.radiosonde_lon,'radiosonde_height':r.radiosonde_height,'distance_km':dist[j],'height_difference_m':g.gnss_height-r.radiosonde_height})
 c=pd.DataFrame(candidates)
 if c.empty:raise RuntimeError('No radiosonde--GNSS spatial candidates found')
 with ThreadPoolExecutor(max_workers=12) as ex:checks=list(ex.map(product_check,c.gnss.unique()))
 q=pd.DataFrame(checks,columns=['gnss','ngl_products_2024_2025','ngl_2024_url','ngl_2025_url','ngl_series']);c=c.merge(q,on='gnss');c=c[c.ngl_products_2024_2025].copy();c['group']=np.where((c.distance_km<=100)&(c.height_difference_m.abs()<=300),'CORE','EXTENDED');c=c.sort_values(['group','radiosonde_source','radiosonde','distance_km'])
 c['nearest_radiosonde_for_gnss']=c.distance_km.eq(c.groupby('gnss').distance_km.transform('min'))
 c.to_csv(a.out/'radiosonde_ngl_all_eligible_pairs.csv',index=False);c[c.group=='CORE'].to_csv(a.out/'radiosonde_ngl_core_pairs.csv',index=False);c[c.group=='EXTENDED'].to_csv(a.out/'radiosonde_ngl_extended_pairs.csv',index=False)
 nearest_rs=c.sort_values(['gnss','distance_km']).drop_duplicates('gnss');nearest_rs.to_csv(a.out/'radiosonde_ngl_unique_nearest_pair_per_gnss.csv',index=False)
 primary=c.sort_values('distance_km').groupby(['radiosonde_source','radiosonde'],as_index=False).first();primary.to_csv(a.out/'radiosonde_ngl_one_primary_gnss_per_radiosonde.csv',index=False)
 bysrc=rs.groupby('radiosonde_source').size().to_dict();paired=c.groupby('radiosonde_source').radiosonde.nunique().to_dict();summary={'test_start':'2024-12-01','test_end':'2025-11-30','era5_bounds':[era_lat_min,era_lat_max,era_lon_min,era_lon_max],'model_height_limit_m':None if not np.isfinite(maxh) else maxh,'height_limit_source':hsource,'radiosonde_stations_considered':len(rs),'radiosonde_by_source':bysrc,'eligible_all_pairs':len(c),'core_pairs':int((c.group=='CORE').sum()),'extended_pairs':int((c.group=='EXTENDED').sum()),'unique_ngl_gnss':int(c.gnss.nunique()),'radiosonde_with_pair_by_source':paired,'unique_nearest_pairs':len(nearest_rs),'primary_one_gnss_per_radiosonde':len(primary),'selection_uses_validation_metrics':False};(a.out/'pair_selection_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2));print(c[['group','radiosonde_source','radiosonde','gnss','distance_km','height_difference_m','nearest_radiosonde_for_gnss']].to_string(index=False))
if __name__=='__main__':main()
