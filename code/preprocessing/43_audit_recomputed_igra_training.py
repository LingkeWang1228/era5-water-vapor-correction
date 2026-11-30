import os
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dir',type=Path,default=Path(os.path.join(os.environ.get('ERA5_IWV_ROOT', '.'), 'Training_data2_recomputed_igra')));a=ap.parse_args();d=pd.read_csv(a.dir/'recomputed_igra_matched_all_rows.csv',parse_dates=['epoch']);checks={
 'finite_all':bool(np.isfinite(d.select_dtypes('number')).all().all()),'duplicate_station_epoch':int(d.duplicated(['station','epoch']).sum()),'iwv_bias_identity_max_abs_error':float((d.IWV_bias-(d.rs_iwv-d.era5_iwv)).abs().max()),'rs_iwv_range_fail':int((~d.rs_iwv.between(.05,80)).sum()),'era5_iwv_range_fail':int((~d.era5_iwv.between(.05,80)).sum()),'vmf3_iwv_range_fail':int((~d.vmf3_iwv.between(.05,80)).sum()),'pressure_range_fail':int((~d.surface_pressure.between(450,1100)).sum()),'temperature_range_fail':int((~d.surface_temp.between(-70,55)).sum()),'dewpoint_above_temp':int((d.surface_dew_point>d.surface_temp+1).sum()),'stations':int(d.station.nunique()),'rows':len(d)}
 checks['pass']=checks['finite_all'] and checks['duplicate_station_epoch']==0 and checks['iwv_bias_identity_max_abs_error']<1e-6 and all(checks[x]==0 for x in ['rs_iwv_range_fail','era5_iwv_range_fail','vmf3_iwv_range_fail','pressure_range_fail','temperature_range_fail','dewpoint_above_temp']) and checks['stations']==54
 (a.dir/'final_physical_qc.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks,indent=2));
 if not checks['pass']:raise SystemExit('PHYSICAL QC FAILED: do not train')
if __name__=='__main__':main()
