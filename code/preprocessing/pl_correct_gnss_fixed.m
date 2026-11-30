function g = pl_correct_gnss_fixed(row,col,Z,hstation,T,P,e,latgrid,longrid)
% Robust pressure-level column integration truncated/extrapolated to station height.
z=squeeze(Z(row,col,:)); t=squeeze(T(row,col,:)); p=squeeze(P(row,col,:)); vap=squeeze(e(row,col,:));
ok=isfinite(z)&isfinite(t)&isfinite(p)&isfinite(vap)&p>0&vap>0&vap<0.5*p;
z=z(ok);t=t(ok);p=p(ok);vap=vap(ok);
[z,ix]=sort(z,'ascend');t=t(ix);p=p(ix);vap=vap(ix);
[z,ia]=unique(z,'stable');t=t(ia);p=p(ia);vap=vap(ia);
assert(numel(z)>=8,'Too few valid ERA5 levels');
assert(hstation<max(z),'Station above ERA5 pressure-level column');

% Bracket station; controlled two-level extrapolation is allowed below the
% lowest pressure-level geopotential height.
if hstation<=z(1), use=1:2; else, j=find(z<=hstation,1,'last'); use=[j j+1]; end
ts=interp1(z(use),t(use),hstation,'linear','extrap');
ps=exp(interp1(z(use),log(p(use)),hstation,'linear','extrap'));
es=exp(interp1(z(use),log(vap(use)),hstation,'linear','extrap'));
% Log-linear extrapolation of vapour pressure below the lowest pressure
% level can otherwise imply RH > 100%.  Enforce saturation consistency at
% the station temperature before integrating the station-to-model column.
tcelsius=ts-273.15;
esat=610.94*exp(17.625*tcelsius/(tcelsius+243.04));
es=min(es,esat);
assert(es>0 && es<0.5*ps && ps>10000 && ps<110000,'Invalid station-level interpolation');

keep=z>hstation;
zc=[flipud(z(keep));hstation]; tc=[flipud(t(keep));ts];
pc=[flipud(p(keep));ps]/100; ec=[flipud(vap(keep));es]/100; % hPa
dz=zc(1:end-1)-zc(2:end); assert(all(dz>0),'Non-positive layer thickness');
k1=77.604;k2=64.79;k3=377600;
N=k1*(pc-ec)./tc+k2*ec./tc+k3*ec./tc.^2;
Nd=k1*(pc-ec)./tc;
ztd=sum(1e-6*.5*(N(1:end-1)+N(2:end)).*dz);
zhd=sum(1e-6*.5*(Nd(1:end-1)+Nd(2:end)).*dz);
ea=.5*(ec(1:end-1)+ec(2:end)); ta=.5*(tc(1:end-1)+tc(2:end));
tm=sum(ea./ta.*dz)/sum(ea./ta.^2.*dz);
g.lat=latgrid(row,col,1);g.lon=longrid(row,col,1);g.ztd=ztd;g.zhd=zhd;g.zwd=ztd-zhd;g.mtemp=tm;
g.station_temp=ts;g.station_pressure_hpa=ps/100;g.station_vapour_hpa=es/100;
% Pressure-level geometric diagnostics (same definitions as the original
% training pipeline, but with monotonic pressure interpolation).
[pu,ip]=unique(p,'stable'); zu=z(ip); tu=t(ip);
[pu,ip]=sort(pu,'ascend'); zu=zu(ip); tu=tu(ip);
levels=[30000 50000 70000 85000 10000];
zl=interp1(pu,zu,levels,'linear','extrap');
tl=interp1(pu,tu,levels(1:4),'linear','extrap');
g.thick_low=zl(3)-zl(4); g.thick_mid=zl(2)-zl(3); g.thick_high=zl(1)-zl(2);
g.tropopause=zl(5);
g.lapse_low=1000*(tl(3)-tl(4))/(zl(3)-zl(4));
g.lapse_mid=1000*(tl(2)-tl(3))/(zl(2)-zl(3));
g.lapse_high=1000*(tl(1)-tl(2))/(zl(1)-zl(2));
end
