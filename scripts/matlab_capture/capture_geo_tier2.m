%CAPTURE_GEO_TIER2 Capture MATLAB TCL reference values for the atmosphere,
%gravity and time-scale functions matched by:
%  TT2GMST, TT2GAST            tt2gmst, tt2gast
%  TT2LMST, TT2LAST            tt2lmst, tt2last
%  NRLMSISE00GasTemp           nrlmsise00_gas_temp
%  getEGMZeta2NCoeffs          load_egm_zeta_to_n_coefficients
%  jacchiaAtmosParam           jacchia_atmos_param (end to end)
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

jul=[2453371.5,0.25;     % 2004-12-?? ,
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
