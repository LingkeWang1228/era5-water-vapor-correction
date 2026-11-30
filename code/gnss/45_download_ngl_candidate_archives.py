"""Download and CRC-check 2024/2025 NGL troposphere archives for spatial candidates."""
from pathlib import Path
from zipfile import ZipFile,BadZipFile
import argparse,csv,os,random,shutil,time,urllib.request
import pandas as pd

def valid(path):
 try:
  with ZipFile(path) as z:return bool(z.namelist()) and z.testzip() is None
 except (OSError,BadZipFile):return False

def fetch(url,dst,retries=5):
 if valid(dst):return 'EXISTING_VALID',dst.stat().st_size,''
 dst.unlink(missing_ok=True);errors=[]
 for attempt in range(1,retries+1):
  part=dst.with_name(dst.name+'.part');part.unlink(missing_ok=True)
  try:
   req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 atmospheric validation research'})
   with urllib.request.urlopen(req,timeout=300) as r,part.open('wb') as f:shutil.copyfileobj(r,f,1024*1024)
   if not valid(part):raise BadZipFile('ZIP/CRC validation failed')
   os.replace(part,dst);return 'DOWNLOADED_VALID',dst.stat().st_size,''
  except Exception as e:
   part.unlink(missing_ok=True);errors.append(f'attempt={attempt} {type(e).__name__}: {e}');time.sleep(min(30,2**attempt+random.random()))
 return 'FAILED',0,' | '.join(errors)

def main():
 ap=argparse.ArgumentParser();h=Path(__file__).resolve().parent;ap.add_argument('--pairs',type=Path,default=h/'igra_ngl_validation_design'/'radiosonde_ngl_all_eligible_pairs.csv');ap.add_argument('--out',type=Path,default=h/'igra_ngl_validation_design'/'ngl_trop_cache');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 p=pd.read_csv(a.pairs,dtype={'gnss':str}).drop_duplicates('gnss');audit=[]
 for k,r in enumerate(p.itertuples(index=False),1):
  for year,url in ((2024,r.ngl_2024_url),(2025,r.ngl_2025_url)):
   dst=a.out/f'{r.gnss}.{year}.trop.zip';status,size,error=fetch(url,dst);audit.append({'gnss':r.gnss,'year':year,'status':status,'bytes':size,'url':url,'path':str(dst),'error':error});print(f'[{k}/{len(p)}] {r.gnss} {year} {status} bytes={size}')
 out=pd.DataFrame(audit);out.to_csv(a.out.parent/'ngl_archive_download_audit.csv',index=False);failed=out[out.status=='FAILED'];print(f'DONE stations={len(p)} archives={len(out)} valid={len(out)-len(failed)} failed={len(failed)}')
 if len(failed):raise SystemExit(2)
if __name__=='__main__':main()
