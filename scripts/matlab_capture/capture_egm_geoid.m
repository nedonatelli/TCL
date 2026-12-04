%CAPTURE_EGM_GEOID Capture MATLAB TCL reference values for
%getEGMGeoidHeight, ported as geoid_height in pytcl/gravity/egm.py.
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f, using the
%coefficient files shipped in matlab-tcl Gravity/data
%(EGM2008_to2190_TideFree, Zeta-to-N_to2160_egm2008, egm96, corrcoef).
%spherHarmonicEval must be the MEX compiled from the in-tree C++
%(CompileCLibraries' recipe): the .m version, through CountingClusterSet
%indexing, takes minutes per point at degree 2190. The script checks this,
%and checks the MEX against the .m on a degree-8 field before capturing.
%
%egm_geoid.csv: one row per (point, configuration): model (0 EGM2008,
%1 EGM96), tideSys (0 tide free, 1 mean tide, 2 zero tide), useNGAApprox,
%patched (1 = the mean-tide line corrected, see below), latitude (deg),
%longitude (deg), geoid height (m). %.17g throughout.
%
%Mean tide: getEGMGeoidHeight.m converts with (1+k)(9.9-26.9 sin^2(lat))
%cm, while its zero-tide line and the conversion's own form
%29.6 (1/3 - sin^2(lat)) (29.6/3 = 9.87 ~ 9.9) use 29.6. pytcl uses 29.6.
%The tideSys=1 rows are captured from both the unmodified file (patched=0)
%and a copy with 26.9 changed to 29.6 (patched=1), placed ahead of the TCL
%on the path; the capture asserts the patch applies exactly once.
%
%Fixtures that need no coefficient file, so they run on CI:
%egm_ellips_param_to_grav.csv: x, y, z, U, gx, gy, gz per point (WGS84),
%  plus a last row with NaN coordinates and U0 = ellipsParam2Grav([]) and
%  W0 for the EGM2008 geoid ellipsoid in its gx slot.
%egm_ellips_harmon.csv: x, y, z, beta, lambda, u, then the 9 entries of
%  getEllipsHarmAxes (column-major) and its 3 norms.
%egm_wgs84_t_coeffs.csv: model, useNGAApprox, n, m, C in, S in, C out,
%  S out, degree 10, the inputs being getEGMGravCoeffs(10).
%
%With EXPORT_DIR set, the coefficient sets are also written as NGA-format
%text (n m C S per line, %.17g, so each double round-trips exactly) for
%pytcl's loaders: EGM2008.cof, EGM96.cof, Zeta-to-N_to2160_egm2008 and
%corrcoef.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end
assert(endsWith(which('spherHarmonicEval'),mexext),...
    'Put the compiled spherHarmonicEval MEX first on the path.');
%MEX against the .m at low degree.
CT=zeros(45,1);ST=zeros(45,1);
for k=1:45, CT(k)=sin(3*k)*0.6^floor(sqrt(2*k)); ST(k)=cos(5*k)*0.6^floor(sqrt(2*k)); end
CT(1)=1;
ptT=[7.1e6,7.1e6,6.5e6;0.3,-2.1,1.0;0.4,0.4,-1.2];
mexV=spherHarmonicEval(CT,ST,ptT,6.4e6,4e14);
mFile=fullfile(fileparts(fileparts(which('NALegendreCosRat'))),'Spherical_Harmonics');
here=pwd; cd(mFile); mV=spherHarmonicEval(CT,ST,ptT,6.4e6,4e14); cd(here);
assert(max(abs(mexV-mV)./abs(mV))<1e-13,'MEX and .m disagree.');

%Latitude, longitude (deg). The first eight are the GeographicLib
%GeoidHeights.dat points used in tests/unit/test_egm_comprehensive.py.
pts=[79.695484, 88.805571;
    -15.244804, 168.747961;
     43.377784, 229.448418;
     69.016564, 344.078885;
    -19.379357, 15.85511;
    -16.074554, 21.79547;
    -11.256389, 286.249745;
    -76.981466, 34.17016;
     90, 0;
    -90, 0;
     27.988056, 86.925278;
    -32.653, -70.011;
     31.5, 35.5;
     0, 0;
     -45, -150]';
latLon=pts*pi/180;

%CI-sized fixtures.
cartPts=[6378137,0,0; 0,0,6356752.314245; 4e6,1e6,4.7e6; 3e6,-2e6,-5e6;
         -1.2e7,8e6,1.5e7; 1e5,2e5,6.4e6]';
[U,g]=ellipsParam2Grav(cartPts);
fid=fopen(fullfile(OUTPUT_DIR,'egm_ellips_param_to_grav.csv'),'w');
for k=1:size(cartPts,2)
    fprintf(fid,'%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n',cartPts(:,k),U(k),g(:,k));
end
U0=ellipsParam2Grav([]);
W0=ellipsParam2Grav([],Constants.WGS84EarthRotationRate,Constants.EGM2008GeoidSemiMajorAxis,Constants.EGM2008GeoidFlattening,Constants.WGS84GMWithAtmosphere);
fprintf(fid,'NaN,NaN,NaN,%.17g,%.17g,NaN,NaN\n',U0,W0);
fclose(fid);
harm=Cart2EllipsHarmon(cartPts);
fid=fopen(fullfile(OUTPUT_DIR,'egm_ellips_harmon.csv'),'w');
for k=1:size(cartPts,2)
    [ax,c]=getEllipsHarmAxes(harm(:,k));
    vals=[cartPts(:,k);harm(:,k);ax(:);c(:)];
    fprintf(fid,'%.17g',vals(1));fprintf(fid,',%.17g',vals(2:end));fprintf(fid,'\n');
end
fclose(fid);
fid=fopen(fullfile(OUTPUT_DIR,'egm_wgs84_t_coeffs.csv'),'w');
for model=[0,1]
    [Cin,Sin]=getEGMGravCoeffs(10,true,model);
    for nga=[false,true]
        [Cout,Sout]=getEGMWGS84TCoeffs(10,nga,model);
        for n=0:10
            for m=0:n
                idx=n*(n+1)/2+m+1;
                fprintf(fid,'%d,%d,%d,%d,%.17g,%.17g,%.17g,%.17g\n',model,nga,n,m,Cin(idx),Sin(idx),Cout(idx),Sout(idx));
            end
        end
    end
end
fclose(fid);

if(exist('EXPORT_DIR','var'))
    exportModel(EXPORT_DIR,0);
    exportModel(EXPORT_DIR,1);
end

fid=fopen(fullfile(OUTPUT_DIR,'egm_geoid.csv'),'w');
for model=[0,1]
    for nga=[false,true]
        coeffData=[];
        if(model==0)
            tideSyss=[0,1,2];
        else
            tideSyss=0;
        end
        for tideSys=tideSyss
            [N,coeffData]=getEGMGeoidHeight(latLon,tideSys,nga,model,coeffData);
            writeRows(fid,model,tideSys,nga,0,pts,N);
        end
    end
end

patchDir=fullfile(tempdir,'pytcl_geoid_patched');
if(~exist(patchDir,'dir')), mkdir(patchDir); end
orig=fileread(which('getEGMGeoidHeight'));
patched=strrep(orig,'(9.9-26.9*sin(latLon(1,:)'').^2)','(9.9-29.6*sin(latLon(1,:)'').^2)');
assert(~strcmp(orig,patched),'patch target not found -- upstream changed?');
assert(numel(strfind(orig,'9.9-26.9'))==1);
pf=fopen(fullfile(patchDir,'getEGMGeoidHeight.m'),'w'); fwrite(pf,patched); fclose(pf);
addpath(patchDir);
for nga=[false,true]
    N=getEGMGeoidHeight(latLon,1,nga,0);
    writeRows(fid,0,1,nga,1,pts,N);
end
rmpath(patchDir);
fclose(fid);

function writeRows(fid,model,tideSys,nga,patched,pts,N)
    for k=1:size(pts,2)
        fprintf(fid,'%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n',...
            model,tideSys,nga,patched,pts(1,k),pts(2,k),N(k));
    end
end

function exportModel(exportDir,model)
    [C,S]=getEGMGravCoeffs([],true,model);
    if(model==0)
        M=2190;name='EGM2008.cof';
    else
        M=360;name='EGM96.cof';
    end
    writeNGA(fullfile(exportDir,name),C,S,M,2);
    [CZ,SZ]=getEGMZeta2NCoeffs([],model);
    if(model==0)
        MZ=2160;nameZ='Zeta-to-N_to2160_egm2008';
    else
        MZ=360;nameZ='corrcoef';
    end
    writeNGA(fullfile(exportDir,nameZ),CZ,SZ,MZ,0);
end

function writeNGA(fileName,C,S,M,nStart)
    fid=fopen(fileName,'w');
    for n=nStart:M
        for m=0:n
            idx=n*(n+1)/2+m+1;
            fprintf(fid,'%d %d %.17g %.17g\n',n,m,C(idx),S(idx));
        end
    end
    fclose(fid);
end
