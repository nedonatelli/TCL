%CAPTURE_COEFFS_UTM_MSIS Capture MATLAB TCL reference values for:
%  getIGRFCoeffs        magnetism.igrf.create_igrf14_coefficients
%  getWMMCoeffs         magnetism.wmm.create_wmm2025_coefficients (WMM) and
%                       magnetism.emm.load_emm_coefficients (WMMHR)
%  findUTMZone          coordinate_systems.projections.utm_zone
%  NRLMSISE00Alt4Pres   atmosphere.nrlmsise00.nrlmsise00_pressure_altitude
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. getIGRFCoeffs,
%getWMMCoeffs and findUTMZone are .m files and ran as shipped;
%NRLMSISE00Alt4Pres is the compiled MEX already in 0_Compiled_Code (built from
%NRLMSISE00Alt4Pres.c and the in-tree nrlmsise-00 sources). The coefficient
%functions are called with fullyNormalize=false, which returns Schmidt
%semi-normalized coefficients in Tesla, the normalization pytcl keeps (in nT).
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g. C and S are MATLAB's ClusterSet order: n = 0..M, m = 0..n. Files:
%  magnetic_coeffs.csv   igrf* and wmm* / wmmhr* cases: year, C, S (wmmhr:
%                        a subset, with its 1-based indices in idx)
%  utm_zone.csv          latLon (rad) and zone with hemisphereFlip false and
%                        true, plus invalidLat
%  nrlmsise_alt4pres.csv day, second, pressure, latLon, Ap, F107, F107A ->
%                        altitude, t, d

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end
d=pi/180;

fid=fopen(fullfile(OUTPUT_DIR,'magnetic_coeffs.csv'),'w');
%An epoch, interpolation inside 1900-2025 (including halfway between two
%epochs), the 2025 reference epoch, the 2025-2030 secular variation, and
%extrapolation before 1900 and after 2030.
igrfYears=[1900,1902.3,1987.6,2012.5,2020,2024.99,2025,2027.5,1895,2031];
for k=1:numel(igrfYears)
    [C,S]=getIGRFCoeffs(igrfYears(k),false);
    name=sprintf('igrf%d',k);
    writeQ(fid,name,'year',igrfYears(k));
    writeQ(fid,name,'C',C.');
    writeQ(fid,name,'S',S.');
end
wmmYears=[2025,2027.3,2030];
for k=1:numel(wmmYears)
    [C,S]=getWMMCoeffs(wmmYears(k),false,0);
    name=sprintf('wmm%d',k);
    writeQ(fid,name,'year',wmmYears(k));
    writeQ(fid,name,'C',C.');
    writeQ(fid,name,'S',S.');
end
%WMMHR is degree 133 (9045 coefficients); keep degrees 0-20, which straddle
%the degree-15 end of its secular variation, and degree 133. idx is the
%1-based ClusterSet index of each kept coefficient.
wmmhrYears=[2025,2026.5];
for k=1:numel(wmmhrYears)
    [C,S]=getWMMCoeffs(wmmhrYears(k),false,1);
    keep=[1:231,(numel(C)-133):numel(C)];
    name=sprintf('wmmhr%d',k);
    writeQ(fid,name,'year',wmmhrYears(k));
    writeQ(fid,name,'idx',keep);
    writeQ(fid,name,'C',C(keep).');
    writeQ(fid,name,'S',S(keep).');
end
fclose(fid);

fid=fopen(fullfile(OUTPUT_DIR,'utm_zone.csv'),'w');
%[lat,lon] in degrees: ordinary zones in both hemispheres, zone boundaries,
%longitudes outside [-180,180), the Norway exception and its edges, the four
%Svalbard exceptions and their edges, and latitudes beyond UTM's -80..84.
pts=[ 0,0; 10,-0.0001; 40,-74; -33.9,151.2; 0,180; 0,-180; 0,359; 0,-361;
      0,5.9999; 0,6;
      56,3; 63.9999,3; 64,3; 56,2.9999; 55.9999,5; 60,7;
      72,5; 72,8.9999; 72,9; 75,20.9999; 75,21; 78,32.9999; 78,33; 80,40;
      71.9999,8; 83.9999,10; 84,10; 85,10; -80,10; -80.0001,10];
for k=1:size(pts,1)
    latLon=pts(k,:).'*d;
    name=sprintf('utm%d',k);
    [zoneNoFlip,invalidLat]=findUTMZone(latLon,false);
    writeQ(fid,name,'latLon',latLon.');
    writeQ(fid,name,'zone',zoneNoFlip);
    writeQ(fid,name,'zoneFlip',findUTMZone(latLon,true));
    writeQ(fid,name,'invalidLat',double(invalidLat));
end
fclose(fid);

fid=fopen(fullfile(OUTPUT_DIR,'nrlmsise_alt4pres.csv'),'w');
%[day,second,pressure(Pa),lat(deg),lon(deg),Ap,F107,F107A]: sea level, the
%tropopause, the stratosphere, the mesosphere and the thermosphere, at
%different seasons, times and solar activity.
cases=[172, 29000, 101325, 60,-70, 4,150,150;
       1, 0, 22632, 0,0, 4,150,150;
       100, 43200, 1000, -45,120, 10,180,160;
       250, 70000, 1, 30,-100, 4,70,70;
       300, 3600, 1e-3, 70,20, 50,250,200];
for k=1:size(cases,1)
    c=cases(k,:);
    [alt,~,t,dd]=NRLMSISE00Alt4Pres(c(1),c(2),c(3),[c(4);c(5)]*d,c(6),c(7),c(8));
    name=sprintf('msis%d',k);
    writeQ(fid,name,'in',[c(1),c(2),c(3),c(4)*d,c(5)*d,c(6),c(7),c(8)]);
    writeQ(fid,name,'altitude',alt);
    writeQ(fid,name,'t',t(:).');
    writeQ(fid,name,'d',dd(:).');
end
fclose(fid);

function writeQ(fid,name,key,M)
    fprintf(fid,'%s,%s,%d,%d',name,key,size(M,1),size(M,2));
    M=M.';
    for v=M(:).'
        fprintf(fid,',%.17g',v);
    end
    fprintf(fid,'\n');
end
