function rebuild_era5_training_features_ascii()
root=fileparts(mfilename('fullpath')); manifest=fullfile(root,'full_training_rebuild_manifest');
pair_file=getenv('PAIR_MANIFEST');if isempty(pair_file),pair_file=fullfile(manifest,'rebuild_product_station_pairs.csv');end
cache=getenv('ERA5_CACHE_DIR');if isempty(cache),cache=fullfile(manifest,'era5_cache');end;if ~exist(cache,'dir'),mkdir(cache);end
addpath(root);
helpers = getenv('ERA5_IWV_MATLAB_HELPERS');
if ~isempty(helpers), addpath(helpers); end
M=readtable(pair_file,'TextType','string');
M.epoch=datetime(M.epoch,'InputFormat','yyyy-MM-dd HH:mm:ss'); files=unique(M.era5_path,'stable');
for fi=1:numel(files)
 fn=files(fi); ix=find(M.era5_path==fn); ep=M.epoch(ix(1)); out=fullfile(cache,sprintf('ERA5_%s.csv',datestr(ep,'yyyymmdd_HHMM')));
 if isfile(out),fprintf('SKIP [%d/%d] %s\n',fi,numel(files),out);continue;end
 fprintf('[%d/%d] %s stations=%d\n',fi,numel(files),fn,numel(ix));
 [T,e,Zg,P,longrid,latgrid]=aps_load_era(char(fn));[T,e,Zg,P,longrid,latgrid]=aps_weather_model_nan_check(T,e,Zg,P,longrid,latgrid);
 T=squeeze(T);e=squeeze(e)*100;P=squeeze(P)*100;Zg=squeeze(Zg);lats=latgrid(:,1,1);lons=longrid(1,:,1);R=table();
 for kk=reshape(ix,1,[])
  lat=M.latitude(kk);lon=M.longitude(kk);h=M.height(kk);lonq=lon;if max(lons)>180&&lonq<0,lonq=lonq+360;elseif max(lons)<=180&&lonq>180,lonq=lonq-360;end
  [~,a]=sort(abs(lats-lat));rr=sort(a(1:2));dl=abs(lons-lonq);if max(lons)>180,dl=min(dl,360-dl);end;[~,a]=sort(dl);cc=sort(a(1:2));
  zb=Zg(rr,cc,:);tb=T(rr,cc,:);pb=P(rr,cc,:);eb=e(rr,cc,:);lab=latgrid(rr,cc,:);lob=longrid(rr,cc,:);
  g0=9.80665;H=zb/g0;grav=9.80616.*(1-.002637*cosd(2*lab)+.0000059*cosd(2*lab).^2);Rmax=6378137;Rmin=6356752;Re=sqrt(1./(cosd(lab).^2/Rmax^2+sind(lab).^2/Rmin^2));z=(H.*Re)./(grav/g0.*Re-H);
  G(1)=pl_correct_gnss_fixed(1,1,z,h,tb,pb,eb,lab,lob);G(2)=pl_correct_gnss_fixed(1,2,z,h,tb,pb,eb,lab,lob);G(3)=pl_correct_gnss_fixed(2,1,z,h,tb,pb,eb,lab,lob);G(4)=pl_correct_gnss_fixed(2,2,z,h,tb,pb,eb,lab,lob);
  glat=[G.lat]';glon=[G.lon]';dlo=abs(glon-lonq);if max(lons)>180,dlo=min(dlo,360-dlo);end;dist=sqrt((glat-lat).^2+(dlo.*cosd(lat)).^2);if any(dist<1e-12),w=double(dist<1e-12);else,w=1./dist;end;w=w/sum(w);
  tm=sum(w.*[G.mtemp]');zwd=sum(w.*[G.zwd]');Q=1e6/(461.522*(22.1+373900/tm));iwv=zwd*1000*Q/10;
  temp=sum(w.*[G.station_temp]')-273.15;pres=sum(w.*[G.station_pressure_hpa]');vap=sum(w.*[G.station_vapour_hpa]');dew=243.04*log(vap/6.1094)/(17.625-log(vap/6.1094));
  vals={M.station_key(kk),M.source(kk),string(M.site(kk)),ep,iwv,temp,pres,dew,sum(w.*[G.thick_low]'),sum(w.*[G.thick_mid]'),sum(w.*[G.thick_high]'),sum(w.*[G.tropopause]'),sum(w.*[G.lapse_low]'),sum(w.*[G.lapse_mid]'),sum(w.*[G.lapse_high]'),tm,zwd};
  row=cell2table(vals,'VariableNames',{'station_key','source','site','epoch','era5_iwv','surface_temp','surface_pressure','surface_dew_point','thick_low','thick_mid','thick_high','tropopause','lapse_low','lapse_mid','lapse_high','era5_tm_k','era5_zwd_m'});R=[R;row];clear G
 end
 writetable(R,out);
end
fprintf('ERA5 REBUILD COMPLETE files=%d cache=%s\n',numel(files),cache);
end
