%CAPTURE_EGM_GRAVITY Reference values for pytcl.gravity.egm's
%gravity_disturbance, gravity_anomaly and deflection_of_vertical, composed
%from MATLAB TCL primitives (a9acd8f, MATLAB R2026a). MATLAB has no
%functions for these quantities; the composition is the definition:
%
%  T, gradT   spherHarmonicEval on getEGMWGS84TCoeffs(M,false) (Cartesian
%             gradient), at the point Cart2Sphere(ellips2Cart([lat;lon;h]))
%  gamma      ellipsParam2Grav(cart): normal gravity incl. centrifugal
%  g          gamma + gradT (W = U + T)
%  delta      g - gamma = gradT, in getENUAxes([lat;lon]) east/north/up
%  dg         |g| - |gamma| (scalar disturbance at the same point)
%  anomaly    -dT/dr - 2T/r (free-air, spherical approximation; Heiskanen
%             and Moritz 2-151), with T's degree-0 term (the GM difference
%             between EGM2008 and WGS84) left out: the NGA/GeographicLib
%             convention, which GeographicLib's Gravity -A reproduces
%  xi, eta    astronomic minus geodetic latitude, and longitude difference
%             times cos(lat), of the zenith -g/|g| (arcsec)
%
%As in capture_egm_geoid.m, spherHarmonicEval must be the MEX compiled from
%the in-tree C++ for the full degree; the script checks it against the .m
%at degree 10 first.
%
%egm_gravity.csv: one row per (degree, point): M, lat (deg), lon (deg),
%h (m), T, delta east/north/up, dg (all m/s^2 or m^2/s^2), anomaly (m/s^2),
%xi, eta (arcsec). M = 10 rows use getEGMGravCoeffs(10) (the inputs in
%egm_wgs84_t_coeffs.csv) and run on CI; M = 2190 rows need EGM2008.cof.
%%.17g throughout.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end
assert(endsWith(which('spherHarmonicEval'),mexext),...
    'Put the compiled spherHarmonicEval MEX first on the path.');

pts=[45, 10, 0;
     27.988056, 86.925278, 0;
    -76.981466, 34.17016, 0;
     0, 0, 0;
    -45, -150, 1000;
     60, 200, 10000;
     89.9, 30, 0;
    -89.95, -60, 500;
     31.5, 35.5, 0;
    -32.653, -70.011, 5000]';

a=Constants.EGM2008SemiMajorAxis;
GM=Constants.EGM2008GM;

[C10,S10]=getEGMWGS84TCoeffs(10,false,0);
cartT=ellips2Cart([pts(1:2,1)*pi/180;pts(3,1)]);
spT=Cart2Sphere(cartT);
[Vmex,gmex]=spherHarmonicEval(C10,S10,spT,a,GM);
mFile=fullfile(fileparts(fileparts(which('NALegendreCosRat'))),'Spherical_Harmonics');
here=pwd; cd(mFile); [Vm,gm]=spherHarmonicEval(C10,S10,spT,a,GM); cd(here);
assert(abs(Vmex-Vm)<=1e-13*abs(Vm)&&norm(gmex-gm)<=1e-13*norm(gm),'MEX and .m disagree.');

fid=fopen(fullfile(OUTPUT_DIR,'egm_gravity.csv'),'w');
for M=[10,2190]
    [C,S]=getEGMWGS84TCoeffs(M,false,0);
    C0=C; C0(1)=0;
    for k=1:size(pts,2)
        lat=pts(1,k)*pi/180; lon=pts(2,k)*pi/180; h=pts(3,k);
        cart=ellips2Cart([lat;lon;h]);
        r=norm(cart);
        [T,gradT]=spherHarmonicEval(C,S,Cart2Sphere(cart),a,GM);
        [~,gam]=ellipsParam2Grav(cart);
        g=gam+gradT;
        u=getENUAxes([lat;lon]);
        delta=u'*gradT;
        dg=norm(g)-norm(gam);
        [T0,gradT0]=spherHarmonicEval(C0,S,Cart2Sphere(cart),a,GM);
        anomaly=-dot(gradT0,cart)/r-2*T0/r;
        zen=-g/norm(g);
        PhiA=atan2(zen(3),hypot(zen(1),zen(2)));
        LamA=atan2(zen(2),zen(1));
        xi=(PhiA-lat)*180/pi*3600;
        eta=wrapRange(LamA-lon,-pi,pi)*cos(lat)*180/pi*3600;
        vals=[M,pts(:,k)',T,delta',dg,anomaly,xi,eta];
        fprintf(fid,'%.17g',vals(1));
        fprintf(fid,',%.17g',vals(2:end));
        fprintf(fid,'\n');
    end
end
fclose(fid);
