%CAPTURE_GEO_TIER2 Capture MATLAB TCL reference values for the atmosphere,
%gravity and time-scale functions matched by:
%  TT2GMST, TT2GAST            tt2gmst, tt2gast
%  TT2LMST, TT2LAST            tt2lmst, tt2last
%  NRLMSISE00GasTemp           nrlmsise00_gas_temp
%  getEGMZeta2NCoeffs          load_egm_zeta_to_n_coefficients
%  jacchiaAtmosParam           jacchia_atmos_param (end to end)
%  quat2RotMat, rotMat2Quat    quat2rotmat, rotmat2quat
%  Cart2Sphere, Cart2Pol,      cart2sphere, cart2pol, pol2cart
%  pol2Cart
%  ellips2Cart                 geodetic2ecef
%  ECEF2ENU, ENU2ECEF,         ecef2enu, enu2ecef, ecef2ned, ned2ecef
%  ECEF2NED, NED2ECEF
%  solveKeplersEq              mean_to_eccentric_anomaly,
%                              mean_to_hyperbolic_anomaly
%  orbEls2State, state2OrbEls  orbital_elements_to_state,
%                              state_to_orbital_elements
%  propagateOrbitKepler        kepler_propagate, kepler_propagate_state
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f.
%
%THE MEX FILES WERE COMPILED FOR THIS CAPTURE. The tree ships these
%functions as stubs that error ("only implemented as a mexed C function"),
%but their C sources are in-tree. They were built from those sources, with
%SOFA from 3rd_Party_Libraries/sofa, into a scratch folder (MEX_DIR), not into
%0_Compiled_Code:
%  NRLMSISE00GasTemp  the compiled MEX already in 0_Compiled_Code (built from
%                     NRLMSISE00GasTemp.c + nrlmsise-00.c + nrlmsise-00_data.c)
%  TT2GMST TT2GAST TT2TDB TT2TAI TAI2TT UTC2TAI TAI2UTC ITRS2TIRS GCRS2TIRS
%  GCRS2ITRS TT2UT1 UTC2Cal cumLeapSec   mex('CFLAGS="$CFLAGS -std=c11"','-R2018a','-outdir',
%                     MEX_DIR,'-I<root>/3rd_Party_Libraries/sofa/src/',
%                     '-I<root>/',<file>.c,'<MEX_DIR>/libsofa_c.a'), where
%                     libsofa_c.a is every sofa/src/*.c compiled with
%                     "clang -c -O -fPIC" and archived with ar. UTC2Cal also
%                     needs -I<root>/Coordinate_Systems/Time/Shared_C_Code/
%                     and Shared_C_Code/UTC2CalC.c on the command line.
%
%Required workspace variables: OUTPUT_DIR, MEX_DIR, and EPHEMERIS_PATH, the
%path to a JPL DE440 binary ephemeris (linux_p1550p2650.440). The tree wants
%the DE440t file; DE440 carries the same planetary/solar/lunar series (the
%"t" file adds TT-TDB), so Sun positions are the same.
%
%jacchiaAtmosParam IS RUN FROM A PATCHED COPY. As shipped it is unrunnable:
%it reads deltaTTUT1, xpyp and dXdY, which are never assigned. The copy adds
%the one missing statement, [xpyp,dXdY,~,deltaTTUT1]=getEOP(UTC1,UTC2), after
%UTC2TT, and returns dec and lha as extra outputs. readJPLEphem is shadowed
%by a copy whose default ephemeris path is EPHEMERIS_PATH, because
%jacchiaAtmosParam and TT2LAT call it without a path. Nothing else is
%changed: the Sun position (JPL ephemeris, TT2TDB, GCRS2ITRS with EOP), the
%local hour angle (TT2LAT) and the Jacchia 1971 physics are MATLAB's own.
%
%TT2LMST and TT2LAST are called with deltaT given and xpyp=[0;0] so getEOP
%is not consulted; the observer is ellips2Cart([lat;lon;h]). One extra block
%repeats a few calls with nonzero polar motion to size what pytcl lacks.
%
%NRLMSISE00GasTemp is called with only (day, second, latLonAlt) for the
%overlap cases. Three more calls pass Ap, F107, F107A to record that the
%MEX ignores them.
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g. Scalars are 1x1. Files:
%  geo_sidereal_gmst_gast.csv   Jul1,Jul2,deltaT -> GMST,GAST (version 2006)
%  geo_sidereal_local.csv       Jul1,Jul2,deltaT,lat,lon,h -> LMST,LAST
%  geo_sidereal_polar.csv       as above plus xpyp -> LMST,LAST
%  geo_msis_gas_temp.csv        day,sec,lla -> t(2),d(9),gas(8) [+AP,F107,F107A]
%  geo_zeta_to_n.csv            model,nm (2xK) -> C,S (1xK)
%  geo_jacchia_e2e.csv          Jul1,Jul2,point,F10,F10b,Kp -> rho,P,T,Te,dec,lha
%  geo_quaternion.csv           q -> R (quat2RotMat); Rin -> qOut (rotMat2Quat)
%  geo_coordinates.csv          Cart2Sphere/Cart2Pol/pol2Cart systemTypes,
%                               ellips2Cart, ECEF/ENU/NED about 8 references
%  geo_kepler_equation.csv      M,e -> E (solveKeplersEq, elliptic, hyperbolic)
%  geo_orbits.csv               classical els -> universal els, state at
%                               several deltaT, state2OrbEls, propagation
%  geo_orbits_degenerate.csv    exactly equatorial states -> state2OrbEls
%
%The quaternion, coordinate and orbit sections call no MEX file. Orbit inputs are classical elements in km (pytcl's units); they
%are turned into Gooding universal elements in meters here, with GM set to
%3.986004418e14 m^3/s^2 (Constants.WGS84GMWithAtmosphere, equal to pytcl's
%GM_EARTH) passed explicitly.

if(~exist('OUTPUT_DIR','var')||~exist('MEX_DIR','var')||~exist('EPHEMERIS_PATH','var'))
    error('Set OUTPUT_DIR, MEX_DIR and EPHEMERIS_PATH before running.');
end
addpath(MEX_DIR);

%% TT2GMST, TT2GAST
epochs=[2451545.0,0;
        2451545.0,0.25;
        2453750.5,0.892482639;
        2460000.5,0.123456;
        2437665.5,0.5;
        2469807.5,0.7;
        2459000.5,0.9999;
        2444239.5,0.5;
        2455197.5,0.3;
        2400000.5,59000.25;
        2461000.0,-0.4;
        2458849.5,0.0];
deltaTs=[0,69.184,-3.2];
fid=fopen(fullfile(OUTPUT_DIR,'geo_sidereal_gmst_gast.csv'),'w');
idx=0;
for e=1:size(epochs,1)
    for dT=deltaTs
        name=sprintf('sid%d',idx);
        emit(fid,name,'Jul',epochs(e,:));
        emit(fid,name,'deltaT',dT);
        emit(fid,name,'GMST',TT2GMST(epochs(e,1),epochs(e,2),2006,dT));
        emit(fid,name,'GAST',TT2GAST(epochs(e,1),epochs(e,2),2006,dT));
        idx=idx+1;
    end
end
fclose(fid);

%% TT2LMST, TT2LAST
lats=[0,0.6,-0.9];
lons=[0,1.2,-2.7,3.1];
fid=fopen(fullfile(OUTPUT_DIR,'geo_sidereal_local.csv'),'w');
idx=0;
for e=1:2:size(epochs,1)
    for dT=deltaTs(1:2)
        for lat=lats
            for lon=lons
                rObs=ellips2Cart([lat;lon;120]);
                name=sprintf('loc%d',idx);
                emit(fid,name,'Jul',epochs(e,:));
                emit(fid,name,'deltaT',dT);
                emit(fid,name,'latLonAlt',[lat,lon,120]);
                emit(fid,name,'LMST',TT2LMST(epochs(e,1),epochs(e,2),rObs,2006,dT,[0;0]));
                emit(fid,name,'LAST',TT2LAST(epochs(e,1),epochs(e,2),rObs,2006,dT,[0;0]));
                idx=idx+1;
            end
        end
    end
end
fclose(fid);

fid=fopen(fullfile(OUTPUT_DIR,'geo_sidereal_polar.csv'),'w');
xpyps=[[2.5e-7;-1.8e-6],[-3e-7;1.1e-6],[1e-6;2.2e-6]];
idx=0;
for k=1:size(xpyps,2)
    for lat=lats
        for lon=lons
            e=2*k;
            rObs=ellips2Cart([lat;lon;120]);
            name=sprintf('pol%d',idx);
            emit(fid,name,'Jul',epochs(e,:));
            emit(fid,name,'deltaT',69.184);
            emit(fid,name,'latLonAlt',[lat,lon,120]);
            emit(fid,name,'xpyp',xpyps(:,k));
            emit(fid,name,'LMST',TT2LMST(epochs(e,1),epochs(e,2),rObs,2006,69.184,xpyps(:,k)));
            emit(fid,name,'LAST',TT2LAST(epochs(e,1),epochs(e,2),rObs,2006,69.184,xpyps(:,k)));
            idx=idx+1;
        end
    end
end
fclose(fid);

%% NRLMSISE00GasTemp
% The compiled MEX in 0_Compiled_Code, not a stub.
fid=fopen(fullfile(OUTPUT_DIR,'geo_msis_gas_temp.csv'),'w');
days=[1,80,172,266,355];
secs=[0,29000,43200,86399,90000];
llas=[ 60*pi/180, -70*pi/180, 400e3;
      -35*pi/180,  120*pi/180, 120e3;
        0,          10*pi/180, 0;
       80*pi/180,  -170*pi/180, 1000e3;
       25*pi/180,   45*pi/180, 250e3;
      -75*pi/180,  -20*pi/180, 60e3];
idx=0;
for d=1:numel(days)
    for s=1:numel(secs)
        lla=llas(mod(idx,size(llas,1))+1,:);
        [gasTable,t,dd]=NRLMSISE00GasTemp(days(d),secs(s),lla(:));
        emitGas(fid,sprintf('msis%d',idx),days(d),secs(s),lla,t,dd,gasTable);
        idx=idx+1;
    end
end
% Not defaults: the MEX should ignore these (nlhs guards in its source).
ignored=[40,200,180; 4,70,70; 15,250,120];
% Rows 1, 5 and 4 of llas are the three above 100 km, where flux and Ap act.
ignoredLLA=llas([1,5,4],:);
for k=1:size(ignored,1)
    lla=ignoredLLA(k,:);
    [gasTable,t,dd]=NRLMSISE00GasTemp(172,43200,lla(:),ignored(k,1),ignored(k,2),ignored(k,3));
    name=sprintf('msisign%d',k);
    emitGas(fid,name,172,43200,lla,t,dd,gasTable);
    emit(fid,name,'apF107F107A',ignored(k,:));
end
fclose(fid);

%% getEGMZeta2NCoeffs
% The tree ships the coefficients as .mat caches of NGA's text files.
fid=fopen(fullfile(OUTPUT_DIR,'geo_zeta_to_n.csv'),'w');
for modelType=0:1
    if(modelType==0)
        Mfull=2160;
        extra=[100,0;100,57;100,100;360,180;720,3;1000,999;1500,750;2159,2159;2160,0;2160,1080;2160,2160];
        label='egm2008';
    else
        Mfull=360;
        extra=[100,50;200,200;300,17;359,358;360,0;360,360];
        label='egm96';
    end
    [Cf,Sf]=getEGMZeta2NCoeffs(Mfull,modelType);
    [Cs,Ss]=getEGMZeta2NCoeffs(20,modelType);
    nCs=(21*22)/2;
    if(numel(Cf)~=(Mfull+1)*(Mfull+2)/2||numel(Cs)~=nCs||any(Cs~=Cf(1:nCs))||any(Ss~=Sf(1:nCs)))
        error('Zeta2N coefficient size or prefix check failed.');
    end
    [nn,mm]=meshgrid(0:20,0:20);
    keep=mm<=nn;
    low=[nn(keep),mm(keep)];
    low=sortrows(low);
    nm=[low;extra];
    k=nm(:,1).*(nm(:,1)+1)/2+nm(:,2)+1;
    emit(fid,label,'nm',nm.');
    emit(fid,label,'C',Cf(k).');
    emit(fid,label,'S',Sf(k).');
end
fclose(fid);

%% jacchiaAtmosParam, end to end
tclRoot='/Users/nedonatelli/Documents/Local Repositories/matlab-tcl';
patchDir=fullfile(tempdir,'geo_tier2_patch');
if(~exist(patchDir,'dir'))
    mkdir(patchDir);
end

src=fileread(fullfile(tclRoot,'Atmosphere_and_Refraction','jacchiaAtmosParam.m'));
head='function [rho,P,T,Te]=jacchiaAtmosParam(Jul1,Jul2,point,F10,F10b,Kp)';
anchor='[TT1,TT2]=UTC2TT(Jul1,Jul2);';
assert(contains(src,head)&&contains(src,anchor));
src=strrep(src,head,'function [rho,P,T,Te,dec,lha]=jacchiaAtmosParamPatched(Jul1,Jul2,point,F10,F10b,Kp)');
src=strrep(src,anchor,[anchor,newline,'[xpyp,dXdY,~,deltaTTUT1]=getEOP(Jul1,Jul2);']);
fid=fopen(fullfile(patchDir,'jacchiaAtmosParamPatched.m'),'w');fwrite(fid,src);fclose(fid);

src=fileread(fullfile(tclRoot,'Astronomical_Code','Ephemeris_Access','readJPLEphem.m'));
old='ephemerisPath=[ScriptFolder,''/data/linux_p1550p2650.440t''];';
assert(contains(src,old));
src=strrep(src,old,['ephemerisPath=''',EPHEMERIS_PATH,''';']);
fid=fopen(fullfile(patchDir,'readJPLEphem.m'),'w');fwrite(fid,src);fclose(fid);
addpath(patchDir);
rehash;
if(~strcmp(which('readJPLEphem'),fullfile(patchDir,'readJPLEphem.m')))
    error('The patched readJPLEphem is not first on the path.');
end

jul=[2453371.5,0.25;     % 2005-01-01
     2455197.5,0.6;
     2457000.5,0.05;
     2458849.5,0.9;
     2459580.5,0.4;
     2460310.5,0.75];
alts=[95,110,150,300,450,700,1200]*1e3;
lats=[-60,-25,10,35,70]*pi/180;
lonsJ=[-170,-80,0.7,95,160]*pi/180;
fluxes=[90,100,1.0; 150,150,3.0; 220,190,7.0];
fid=fopen(fullfile(OUTPUT_DIR,'geo_jacchia_e2e.csv'),'w');
idx=0;
for a=1:numel(alts)
    for l=1:numel(lats)
        idx=idx+1;
        jd=jul(mod(idx,size(jul,1))+1,:);
        fl=fluxes(mod(idx,3)+1,:);
        point=[lats(l);lonsJ(mod(idx*2,numel(lonsJ))+1);alts(a)];
        [rho,P,T,Te,dec,lha]=jacchiaAtmosParamPatched(jd(1),jd(2),point,fl(1),fl(2),fl(3));
        name=sprintf('jac%d',idx);
        emit(fid,name,'Jul',jd);
        emit(fid,name,'point',point.');
        emit(fid,name,'flux',fl);
        emit(fid,name,'out',[rho,P,T,Te,dec,lha]);
    end
end
fclose(fid);

%% quat2RotMat, rotMat2Quat (right-handed, the MATLAB default)
qRaw=[1 0 0 0;
      0 1 0 0;
      0 0 1 0;
      0 0 0 1;
      0.5 0.5 0.5 0.5;
      -0.5 0.5 -0.5 0.5;
      0.9 0.1 -0.3 0.2;
      0.1 0.9 -0.3 0.2;
      0.1 0.2 0.9 -0.3;
      0.1 -0.3 0.2 0.9;
      1e-9 0.6 0 0.8;
      0 1 2 2;
      -1e-12 -1 0 0;
      0.3 -0.4 0.5 -0.7;
      1 1e-8 0 0;
      -0.2 0.3 0.1 0.9];
fid=fopen(fullfile(OUTPUT_DIR,'geo_quaternion.csv'),'w');
for k=1:size(qRaw,1)
    q=(qRaw(k,:)/norm(qRaw(k,:))).';
    name=sprintf('qm%d',k-1);
    emit(fid,name,'q',q.');
    emit(fid,name,'R',quat2RotMat(q,'right'));
    emit(fid,name,'qBack',rotMat2Quat(quat2RotMat(q,'right'),'right').');
end
axes3=[1 0 0;0 1 0;0 0 1;1 2 2;1 -1 1;-3 -4 0;-1 0.2 0.1;0.2 -1 0.3;0.1 0.3 -1];
angles=[0,1e-8,1,2,pi/2,3,pi-1e-6,pi-1e-9,pi,pi+0.5,5.5];
idx=0;
for a=1:size(axes3,1)
    u=axes3(a,:).'/norm(axes3(a,:));
    ux=[0 -u(3) u(2);u(3) 0 -u(1);-u(2) u(1) 0];
    for th=angles
        R=cos(th)*eye(3)+sin(th)*ux+(1-cos(th))*(u*u.');
        name=sprintf('rm%d',idx);
        emit(fid,name,'axis',u.');
        emit(fid,name,'angle',th);
        emit(fid,name,'Rin',R);
        emit(fid,name,'qOut',rotMat2Quat(R,'right').');
        idx=idx+1;
    end
end
fclose(fid);

%% Coordinate conversions
fid=fopen(fullfile(OUTPUT_DIR,'geo_coordinates.csv'),'w');
pts3=[1 2 3; -1 2 -3; 3 0 0; 0 3 0; 0 0 3; 0 0 -3; -3 0 0; -3 1e-20 0;
      -3 -1e-20 0; 1e-8 1e-8 1; 1e-9 0 1; 1 1e-9 -1e-7; 1e6 -2e6 5e5;
      6.4e6 1e3 -3e3; 1e-30 1e-30 1e-30; 0 0 0; 0 -2 0; 1e-6 -1e-6 -1e3].';
emit(fid,'sphere','pts',pts3);
for st=0:3
    emit(fid,'sphere',sprintf('sys%d',st),Cart2Sphere(pts3,st));
end
pts2=[1 2; -1 2; 3 0; 0 3; 0 -3; -3 1e-20; -3 -1e-20; 1e-9 1e-9; 1e6 -2e6; 0 0; 5 -5; -2 -1e-9].';
emit(fid,'pol','pts',pts2);
for st=0:1
    emit(fid,'pol',sprintf('sys%d',st),Cart2Pol(pts2,st));
end
polIn=[0 1 5 1e6 3.7 2 1 4 0.5 1e-3 7 2;
       0 pi/2 pi -pi 2.5 -2.5 10 1e-9 3*pi/2 -3*pi/2 2*pi -1e-9];
emit(fid,'polcart','pts',polIn);
for st=0:1
    emit(fid,'polcart',sprintf('sys%d',st),pol2Cart(polIn,st));
end
llh=[0 0 0; 0.6 1.2 120; -0.9 -2.7 5000; pi/2 0 0; -pi/2 2 100; pi/2-1e-9 0.3 100;
     -pi/2+1e-7 3 -50; 0.35 -3.1 8848; 1.2 3.14159 -1e4; 0.7 6 4e7; 0 -pi 0;
     0.5 1 2e5].';
emit(fid,'ellips','pts',llh);
emit(fid,'ellips','wgs84',ellips2Cart(llh));
aHay=6378388;
fHay=1/297;
emit(fid,'ellips','aHay',aHay);
emit(fid,'ellips','fHay',fHay);
emit(fid,'ellips','hayford',ellips2Cart(llh,aHay,fHay));

refs=[0 0 0; 0.6 1.2 120; -0.9 -2.7 5000; pi/2-1e-9 0.3 100; pi/2 0.7 0;
      -pi/2+1e-7 3 -50; 0.35 -3.1 8848; 0.5 1 200];
tgtOff=[0 0 0; 1e-3 2e-3 100; -0.05 0.1 1e4; 0.3 -0.4 3e5; 1e-6 -1e-6 5;
        -0.2 0.2 -10].';
localIn=[100 200 300; 1e5 -2e5 5e4; -1e6 5e5 -3e5; 0 0 0; 1 -1 1; 6e6 1e6 -2e6;
         0 0 -400; 1e-3 2e-3 -3e-3].';
for k=1:size(refs,1)
    ref=refs(k,:).';
    name=sprintf('frame%d',k-1);
    if(k==size(refs,1))
        aF=aHay;
        fF=fHay;
    else
        aF=Constants.WGS84SemiMajorAxis;
        fF=Constants.WGS84Flattening;
    end
    ecef=ellips2Cart(ref+tgtOff,aF,fF);
    [enu,Mrot]=ECEF2ENU(ref,ecef,aF,fF);
    emit(fid,name,'ref',ref.');
    emit(fid,name,'a',aF);
    emit(fid,name,'f',fF);
    emit(fid,name,'ecef',ecef);
    emit(fid,name,'enu',enu);
    emit(fid,name,'ned',ECEF2NED(ref,ecef,aF,fF));
    emit(fid,name,'M',Mrot);
    emit(fid,name,'localIn',localIn);
    emit(fid,name,'ecefFromEnu',ENU2ECEF(ref,localIn,aF,fF));
    emit(fid,name,'ecefFromNed',NED2ECEF(ref,localIn,aF,fF));
end
fclose(fid);

%% solveKeplersEq
fid=fopen(fullfile(OUTPUT_DIR,'geo_kepler_equation.csv'),'w');
MEll=[0,1e-12,1e-6,1e-3,0.1,0.5,1,2,3,pi-1e-9,pi,4,5,6,2*pi-1e-6,-1,-3,7,10,100];
eEll=[0,1e-9,0.1,0.5,0.9,0.99,0.999,1-1e-6,1-1e-9];
idx=0;
for e=eEll
    Es=zeros(size(MEll));
    for m=1:numel(MEll)
        Es(m)=solveKeplersEq(MEll(m),e);
    end
    name=sprintf('ell%d',idx);
    emit(fid,name,'e',e);
    emit(fid,name,'M',MEll);
    emit(fid,name,'E',Es);
    idx=idx+1;
end
MHyp=[-1e5,-100,-1,-1e-3,0,1e-12,1e-9,1e-6,0.01,0.5,2,10,1000,1e5];
eHyp=[1+1e-9,1+1e-6,1.01,1.5,3,50];
idx=0;
for e=eHyp
    Hs=zeros(size(MHyp));
    for m=1:numel(MHyp)
        Hs(m)=solveKeplersEq(MHyp(m),e);
    end
    name=sprintf('hyp%d',idx);
    emit(fid,name,'e',e);
    emit(fid,name,'M',MHyp);
    emit(fid,name,'E',Hs);
    idx=idx+1;
end
fclose(fid);

%% Orbit element conversion and Kepler propagation
GMo=3.986004418e14;
%[a (km, negative for hyperbolic), e, i, Omega, omega, nu] (radians).
clsEls=[7000   0.01   0.9    1.0  0.5  0.3;
        26560  0.74   1.1    4.0  4.7  3.5;
        40000  0.95   0.3    2.0  1.0  5.9;
        7200   1e-9   0.5    2.5  1.5  2.0;
        7200   1e-6   0.5    2.5  1.5  2.0;
        8000   0.1    1e-9   0.4  2.0  1.0;
        8000   0.1    1e-6   0.4  2.0  1.0;
        8000   0.1    pi-1e-7 0.4 2.0  1.0;
        9000   0.2    pi/2   3.0  0.1  4.0;
        42164  0.0003 0.001  5.0  3.0  6.0;
        30000  0.999  0.8    1.0  2.0  0.5;
        30000  0.999  0.8    1.0  2.0  -3.0;
        7000   0.0    0.6    1.0  0.0  1.0;
        -20000 1.5    0.7    2.0  1.0  0.8;
        -20000 1.5    0.7    2.0  1.0  -1.0;
        -9000  3.0    2.0    0.5  4.0  1.5;
        -50000 1.0001 0.4    5.5  0.3  0.05;
        -30000 1.2    pi/2   0.0  6.0  -0.5];
dTs=[0,1800,50000];
dTprop=[0,60,1800,3600,20000,50000,86400,300000];
fid=fopen(fullfile(OUTPUT_DIR,'geo_orbits.csv'),'w');
for k=1:size(clsEls,1)
    c=clsEls(k,:);
    aM=c(1)*1e3;
    e=c(2);
    n=sqrt(GMo/abs(aM)^3);
    M=nu2M(c(6),e);
    univ=[GMo/aM;aM*(1-e);c(3);c(4);c(5);M/n];
    states=zeros(6,numel(dTs));
    for j=1:numel(dTs)
        states(:,j)=orbEls2State(univ,dTs(j),0,GMo);
    end
    state0=states(:,1);
    back=state2OrbEls(state0,0,GMo);
    nuBack=univ2nu(back,GMo);
    prop=zeros(6,numel(dTprop));
    for j=1:numel(dTprop)
        prop(:,j)=propagateOrbitKepler(state0,dTprop(j),GMo);
    end
    name=sprintf('orb%d',k-1);
    emit(fid,name,'cls',c);
    emit(fid,name,'univIn',univ.');
    emit(fid,name,'dT',dTs);
    emit(fid,name,'state',states);
    emit(fid,name,'univOut',back.');
    emit(fid,name,'nuOut',nuBack);
    emit(fid,name,'dTprop',dTprop);
    emit(fid,name,'prop',prop);
end
fclose(fid);

%Exactly equatorial states: z is exactly zero so Gooding takes the
%"orbit in the reference plane" branch, where Omega is set to 0.
fid=fopen(fullfile(OUTPUT_DIR,'geo_orbits_degenerate.csv'),'w');
eqEls=[7000e3 0    0.0 0.0;
       7000e3 0    0.0 2.0;
       9000e3 0.2  0.7 2.0;
       26560e3 0.74 5.0 0.4];
idx=0;
for k=1:size(eqEls,1)
    for retro=[false,true]
        aM=eqEls(k,1);
        e=eqEls(k,2);
        w=eqEls(k,3);
        nu=eqEls(k,4);
        p=aM*(1-e^2);
        r=p/(1+e*cos(nu));
        rP=r*[cos(nu);sin(nu)];
        vP=sqrt(GMo/p)*[-sin(nu);e+cos(nu)];
        Rw=[cos(w) -sin(w);sin(w) cos(w)];
        rr=Rw*rP;
        vv=Rw*vP;
        if(retro)
            rr(2)=-rr(2);
            vv(2)=-vv(2);
        end
        state=[rr;0;vv;0];
        back=state2OrbEls(state,0,GMo);
        name=sprintf('deg%d',idx);
        emit(fid,name,'state',state.');
        emit(fid,name,'retro',double(retro));
        emit(fid,name,'univOut',back.');
        emit(fid,name,'nuOut',univ2nu(back,GMo));
        emit(fid,name,'dTprop',dTprop);
        prop=zeros(6,numel(dTprop));
        for j=1:numel(dTprop)
            prop(:,j)=propagateOrbitKepler(state,dTprop(j),GMo);
        end
        emit(fid,name,'prop',prop);
        idx=idx+1;
    end
end
fclose(fid);
disp('capture_geo_tier2 done');

function emit(fid,name,key,M)
    fprintf(fid,'%s,%s,%d,%d',name,key,size(M,1),size(M,2));
    M=M.';
    for v=M(:).'
        fprintf(fid,',%.17g',v);
    end
    fprintf(fid,'\n');
end

function emitGas(fid,name,day,sec,lla,t,d,gasTable)
    gas=zeros(1,size(gasTable,1));
    names=cell(1,size(gasTable,1));
    for i=1:size(gasTable,1)
        names{i}=gasTable{i,1};
        gas(i)=gasTable{i,2};
    end
    emit(fid,name,'day',day);
    emit(fid,name,'sec',sec);
    emit(fid,name,'lla',lla);
    emit(fid,name,'t',t(:).');
    emit(fid,name,'d',d(:).');
    emit(fid,name,'gas',gas);
    fprintf(fid,'%s,%s,%d,%d,%s\n',name,'gasNames',1,numel(names),strjoin(names,','));
end

function M=nu2M(nu,e)
    if(e<1)
        E=2*atan2(sqrt(1-e)*sin(nu/2),sqrt(1+e)*cos(nu/2));
        M=E-e*sin(E);
    else
        H=2*atanh(sqrt((e-1)/(e+1))*tan(nu/2));
        M=e*sinh(H)-H;
    end
end

function nu=univ2nu(univ,GM)
    alpha=univ(1);
    q=univ(2);
    tau=univ(6);
    a=GM/alpha;
    e=1-q/a;
    n=sqrt(GM/abs(a)^3);
    M=n*tau;
    if(e==0)
        nu=0;
    elseif(e<1)
        E=solveKeplersEq(M,e);
        nu=2*atan2(sqrt(1+e)*sin(E/2),sqrt(1-e)*cos(E/2));
    else
        H=solveKeplersEq(M,e);
        nu=2*atan(sqrt((e+1)/(e-1))*tanh(H/2));
    end
end
