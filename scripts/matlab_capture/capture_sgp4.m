%CAPTURE_SGP4 Capture MATLAB TCL reference values for propagateOrbitSGP4
%(pytcl.astronomical.sgp4.sgp4_propagate).
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. propagateOrbitSGP4
%is a MEX built from propagateOrbitSGP4.cpp and Vallado's SGP4.cpp with the
%build line in CompileCLibraries.m. SGP4.cpp does not compile with clang as
%shipped: the #ifdef _MSC_VER guards around its strcpy_s/sscanf_s/scanf_s
%calls are commented out. It was built unmodified with a force-included
%header (-include). The MEX reaches only strcpy_s, copying the satellite-
%number string in sgp4init, and passes a null pointer there; the shim, like
%MSVC's strcpy_s, empties the destination and returns EINVAL. The
%sscanf_s/scanf_s calls in the TLE reader, which the MEX never calls, abort:
%
%  static inline int strcpy_s(char *d, std::size_t n, const char *s) {
%      if (s == nullptr) {d[0] = '\0'; return EINVAL;}
%      std::strncpy(d, s, n); d[n - 1] = '\0'; return 0;}
%  #define sscanf_s(...) (std::abort(), 0)
%  #define scanf_s(...) (std::abort(), 0)
%
%  mex('CXXFLAGS="$CXXFLAGS -std=c++17 -include msvc_shim.h"','-R2018a',...
%      '-outdir',MEX_DIR,'-I./3rd_Party_Libraries/SGP4/cpp/','-I./',...
%      './Astronomical_Code/propagateOrbitSGP4.cpp',...
%      './3rd_Party_Libraries/SGP4/cpp/SGP4.cpp')
%
%TLE2SGP4OrbEls needs the time-scale MEX files (Cal2UTC and friends) from
%capture_time_scales.m on the path.
%
%pytcl implements only the "improved" operation mode on WGS-72, so the
%comparison uses opsMode=1 and gravityModel=0. Each TLE is propagated twice:
%with the TT epoch TLE2SGP4OrbEls returns (MATLAB's pipeline), and with the
%UTC epoch the TLE states (Vallado's convention and pytcl's), split as the
%Julian date of 0h on 1 January plus the TLE's day count minus 1.
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g. sgp4.csv: per TLE the SGP4Elements (el), the time offsets in seconds
%(dt), and 6xN states in m and m/s for the TT epoch (xTT) and the UTC epoch
%(xUTC), with error codes (errTT, errUTC). The TLE lines themselves are in
%tests/validation/test_sgp4_matlab.py.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end
assert(endsWith(which('propagateOrbitSGP4'),mexext),...
    'Put the compiled propagateOrbitSGP4 MEX first on the path.');

%Near-earth (ISS), near-earth below 220 km perigee (SGP4's simplified drag),
%24-hour resonance (GEO), 12-hour resonance at high eccentricity (Molniya)
%and low (GPS), non-resonant deep space at low inclination and retrograde,
%and Vallado's 11801 transfer orbit (its lines, from SGP4-VER.TLE, given
%their checksum digit; MATLAB reads fixed columns, so this changes nothing).
tles={'iss','1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9997',...
            '2 25544  51.6400 247.4627 0006703 130.5360 325.0288 15.49815350479003';
      'lowPerigee','1 99001U 24001A   24001.50000000  .00050000  00000-0  50000-3 0  9991',...
            '2 99001  65.0000 100.0000 0120000  90.0000 270.0000 15.90000000    10';
      'geo','1 25872U 99046A   24001.50000000 -.00000098  00000-0  00000-0 0  9992',...
            '2 25872   0.0182 254.6431 0002269 195.0731 178.1197  1.00270298 88927';
      'molniya','1 25485U 98054A   24001.50000000  .00000200  00000-0  00000-0 0  9994',...
            '2 25485  63.1706 156.0074 7148063 264.9797  15.4390  2.00612394185378';
      'gps','1 24876U 97035A   24001.50000000 -.00000029  00000-0  00000-0 0  9995',...
            '2 24876  55.5460 106.1477 0102184  54.6647 306.4059  2.00565165194155';
      'lowInclination','1 25485U 98054A   24001.50000000  .00000200  00000-0  00000-0 0  9994',...
            '2 25485   3.5000 156.0074 0050000 264.9797  15.4390  2.50000000185379';
      'retrograde','1 25485U 98054A   24001.50000000  .00000200  00000-0  00000-0 0  9994',...
            '2 25485 145.0000 156.0074 0500000 264.9797  15.4390  3.50000000185372';
      'vallado11801','1 11801U          80230.29629788  .01431103  00000-0  14311-1      13',...
            '2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13'};
dtMinutes=[-1440,0,60,720,4320];
dt=dtMinutes*60;

fid=fopen(fullfile(OUTPUT_DIR,'sgp4.csv'),'w');
for k=1:size(tles,1)
    name=tles{k,1};
    l1=tles{k,2};
    [el,TT1,TT2]=TLE2SGP4OrbEls(l1,tles{k,3});
    epochYear=str2double(l1(19:20));
    epochDays=str2double(l1(21:32));
    if(epochYear<57)
        year=epochYear+2000;
    else
        year=epochYear+1900;
    end
    %Vallado's jday for 0h on 1 January of year.
    jdJan1=367*year-floor(7*(year+floor(10/12))/4)+floor(275/9)+1+1721013.5;
    [xTT,errTT]=propagateOrbitSGP4(el,dt,TT1,TT2,1,0);
    [xUTC,errUTC]=propagateOrbitSGP4(el,dt,jdJan1,epochDays-1,1,0);
    writeQ(fid,name,'el',el(:).');
    writeQ(fid,name,'dt',dt);
    writeQ(fid,name,'xTT',xTT);
    writeQ(fid,name,'errTT',errTT(:).');
    writeQ(fid,name,'xUTC',xUTC);
    writeQ(fid,name,'errUTC',errUTC(:).');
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
