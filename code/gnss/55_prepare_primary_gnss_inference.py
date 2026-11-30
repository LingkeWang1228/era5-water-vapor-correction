import os
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
DESIGN=HERE/'igra_ngl_validation_design'
pairs=pd.read_csv(DESIGN/'radiosonde_ngl_one_primary_gnss_per_radiosonde.csv',dtype={'gnss':str,'radiosonde':str})
epochs=pd.date_range('2024-12-01','2025-12-01',freq='6h',inclusive='left')
era_root=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'era5_grid'))
vmf_root=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'VMF3'))
era={p.name:p for p in era_root.rglob('ERA5_*.nc')}
rows=[];missing=[]
for ep in epochs:
 name=f'ERA5_{ep:%Y%m%d_%H%M}.nc';ef=era.get(name);vf=vmf_root/str(ep.year)/f'VMF3_{ep:%Y%m%d}.H{ep:%H}'
 if ef is None or not vf.exists():missing.append({'epoch':ep,'era5_missing':ef is None,'vmf3_missing':not vf.exists()});continue
 for r in pairs.itertuples(index=False):
  rows.append({'station_key':f'ngl::{r.gnss}','source':'ngl','site':r.gnss,'epoch':ep,'latitude':r.gnss_lat,'longitude':r.gnss_lon,'height':r.gnss_height,'workbook':'','era5_path':str(ef),'vmf3_path':str(vf),'radiosonde_source':r.radiosonde_source,'radiosonde':r.radiosonde,'group':r.group,'distance_km':r.distance_km,'height_difference_m':r.height_difference_m})
out=DESIGN/'primary98_gnss_product_manifest.csv';pd.DataFrame(rows).to_csv(out,index=False);pd.DataFrame(missing).to_csv(DESIGN/'primary98_missing_products.csv',index=False)
if missing:raise SystemExit(f'MISSING PRODUCT EPOCHS: {len(missing)}')
print(f'READY pairs={len(pairs)} epochs={len(epochs)} rows={len(rows)} out={out}')
