%% Rebuild IGRA2 radiosonde IWV using the official fixed-width level layout.
% New output directory is used deliberately: old products are never overwritten.
clear; clc;

input_dir  = fullfile(getenv('ERA5_IWV_ROOT'), 'igra_rs_database');
output_dir = fullfile(getenv('ERA5_IWV_ROOT'), 'RS_iwv_igra_fixed');
audit_file = fullfile(output_dir,'igra_iwv_profile_audit.csv');
start_date = datetime(2021,11,1,0,0,0);
end_date   = datetime(2025,11,30,23,59,59);

if ~exist(output_dir,'dir'), mkdir(output_dir); end
zips = dir(fullfile(input_dir,'*-data.txt.zip'));
assert(~isempty(zips),'No *-data.txt.zip files found in %s',input_dir);

g = 9.80665;
epsilon = 0.62198;
audit = table();

for f = 1:numel(zips)
    zip_path = fullfile(zips(f).folder,zips(f).name);
    station_id = extractBefore(zips(f).name,'-data');
    fprintf('[%d/%d] %s\n',f,numel(zips),station_id);
    tmp = tempname; mkdir(tmp);
    cleanup_tmp = onCleanup(@() safeRmdir(tmp));
    unzip(zip_path,tmp);
    txt = dir(fullfile(tmp,'*.txt'));
    assert(~isempty(txt),'No txt found inside %s',zip_path);
    fid = fopen(fullfile(txt(1).folder,txt(1).name),'rt');
    assert(fid>=0,'Cannot open extracted file for %s',station_id);
    cleanup_fid = onCleanup(@() safeFclose(fid));

    rows = [];
    while true
        line = fgetl(fid);
        if ~ischar(line), break; end
        if isempty(line) || line(1)~='#' || numel(line)<36, continue; end

        yyyy = fieldNum(line,14,17,1);
        mm   = fieldNum(line,19,20,1);
        dd   = fieldNum(line,22,23,1);
        hh   = fieldNum(line,25,26,1);
        nlev = fieldNum(line,33,36,1);
        if any(~isfinite([yyyy mm dd hh nlev])) || nlev<1 || ...
                mm<1 || mm>12 || dd<1 || dd>31 || hh<0 || hh>23
            continue
        end
        try
            epoch = datetime(yyyy,mm,dd,hh,0,0);
        catch
            % Malformed calendar date; still consume the declared levels.
            for k=1:nlev, if ~ischar(fgetl(fid)), break; end, end
            continue
        end
        P=[]; Z=[]; Tc=[]; Tdc=[];

        for k=1:nlev
            lev = fgetl(fid);
            if ~ischar(lev), break; end
            % IGRA2 level record: PRESS 10-15 Pa; GPH 17-21 m;
            % TEMP 23-27 in 0.1 degC; DPDP 35-39 in 0.1 degC.
            p  = fieldNum(lev,10,15,1);
            z  = fieldNum(lev,17,21,1);
            t  = fieldNum(lev,23,27,0.1);
            dp = fieldNum(lev,35,39,0.1);
            if any(~isfinite([p z t dp])), continue; end
            if p<=0 || p==99999 || z<-500 || t<-100 || t>60 || dp<0 || dp>100
                continue
            end
            td = t-dp;
            if td<-120 || td>t+1e-6, continue; end
            P(end+1,1)=p; Z(end+1,1)=z; Tc(end+1,1)=t; Tdc(end+1,1)=td; %#ok<AGROW>
        end

        if epoch<start_date || epoch>end_date
            continue
        end

        n_raw = numel(P); status="PASS"; iwv=NaN;
        if n_raw<8
            status="REJECT_FEW_MOIST_LEVELS";
        else
            [P,ix]=sort(P,'descend'); Z=Z(ix); Tc=Tc(ix); Tdc=Tdc(ix);
            [P,ia]=unique(P,'stable'); Z=Z(ia); Tc=Tc(ia); Tdc=Tdc(ia);
            e = 611.2.*exp(17.67.*Tdc./(Tdc+243.5));
            ok = isfinite(e) & e>0 & e<0.5.*P;
            P=P(ok); Z=Z(ok); Tc=Tc(ok); Tdc=Tdc(ok); e=e(ok);
            if numel(P)<8
                status="REJECT_FEW_VALID_LEVELS";
            elseif min(P)>30000
                status="REJECT_NO_UPPER_COVERAGE";
            elseif max(P)<50000 || max(P)-min(P)<30000
                status="REJECT_NO_LOWER_COVERAGE";
            else
                q = epsilon.*e./(P-(1-epsilon).*e);
                iwv = sum(0.5.*(q(1:end-1)+q(2:end)).*(P(1:end-1)-P(2:end)))/g;
                if ~isfinite(iwv) || iwv<=0 || iwv>80
                    status="REJECT_IWV_RANGE"; iwv=NaN;
                end
            end
        end

        if isempty(P)
            n_valid=0; pmax=NaN; pmin=NaN; zlow=NaN; sp=NaN; st=NaN; sd=NaN;
        else
            n_valid=numel(P); pmax=max(P); pmin=min(P); zlow=Z(1);
            sp=P(1)/100; st=Tc(1); sd=Tdc(1);
        end
        audit=[audit; table(string(station_id),epoch,string(status),n_raw,n_valid,pmax/100,pmin/100,zlow,iwv, ...
            'VariableNames',{'station','epoch','status','n_raw_moist','n_valid_moist','p_bottom_hpa','p_top_hpa','z_bottom_m','iwv_mm'})]; %#ok<AGROW>
        if status=="PASS"
            rows=[rows; yyyy mm dd hh iwv sp st sd n_valid pmax/100 pmin/100 zlow]; %#ok<AGROW>
        end
    end

    if ~isempty(rows)
        out=array2table(rows,'VariableNames',{'year','month','day','hour','precipitable_water_mm', ...
            'surface_pressure_hpa','surface_temperature_c','surface_dewpoint_c','valid_moist_levels', ...
            'bottom_pressure_hpa','top_pressure_hpa','bottom_height_m'});
        writetable(out,fullfile(output_dir,sprintf('radiosonde_%s_202111_202511_pw_surface.xlsx',station_id)));
    end
    clear cleanup_fid cleanup_tmp
end

writetable(audit,audit_file);
fprintf('DONE profiles=%d pass=%d output=%s\n',height(audit),sum(audit.status=="PASS"),output_dir);

function x=fieldNum(s,a,b,scale)
if numel(s)<b, x=NaN; return; end
token=strtrim(s(a:b));
x=str2double(token);
if isempty(token) || ~isfinite(x) || ismember(x,[-9999 -8888 -99999 -88888])
    x=NaN;
else
    x=x*scale;
end
end

function safeFclose(fid)
if fid>=0, fclose(fid); end
end

function safeRmdir(p)
if exist(p,'dir'), rmdir(p,'s'); end
end
