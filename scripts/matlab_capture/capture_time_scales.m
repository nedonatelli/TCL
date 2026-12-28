%CAPTURE_TIME_SCALES Capture MATLAB TCL reference values for the time-scale
%conversions matched by pytcl.astronomical.time_scales:
%  UTC2TAI, TAI2UTC, UTC2TT, TT2UTC     utc2tai, tai2utc, utc2tt, tt2utc
%  UTC2GPS, GPS2UTC, TAI2GPS, GPS2TAI   utc2gps, gps2utc, tai2gps, gps2tai
%  TAI2TT, TT2TAI                       tai2tt, tt2tai
%  TT2TDB, TDB2TT                       tt2tdb, tdb2tt
%  TT2TCG, TCG2TT, TDB2TCB, TCB2TDB     tt2tcg, tcg2tt, tdb2tcb, tcb2tdb
%  BesselEpoch2TDB, TDB2BesselEpoch     besselian_epoch2tdb,
%                                       tdb2besselian_epoch
%  JulDate2JulEpoch, JulEpoch2JulDate   jul_date2jul_epoch, jul_epoch2jul_date
%  Cal2UTC                              cal2utc
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f.
%
%THE MEX FILES WERE COMPILED FOR THIS CAPTURE. The tree ships UTC2TAI,
%TAI2UTC, TAI2TT, TT2TAI, TT2TDB, TDB2TT, TT2TCG, TCG2TT, TDB2TCB, TCB2TDB,
%BesselEpoch2TDB, TDB2BesselEpoch, JulDate2JulEpoch, JulEpoch2JulDate and
%Cal2UTC as stubs that error ("only implemented as a mexed C function"); their
%C sources are in-tree. Each was built into a scratch folder (MEX_DIR), not
%0_Compiled_Code, with
%  mex('CFLAGS="$CFLAGS -std=c11"','-R2018a','-outdir',MEX_DIR,
%      '-I<root>/3rd_Party_Libraries/sofa/src/','-I<root>/',
%      '-I<root>/Coordinate_Systems/Time/Shared_C_Code/',<file>.c,
%      '<MEX_DIR>/libsofa_c.a')
%where libsofa_c.a is every 3rd_Party_Libraries/sofa/src/*.c compiled with
%"clang -c -O -fPIC" and archived with ar. UTC2TT, TT2UTC, UTC2GPS, GPS2UTC,
%TAI2GPS and GPS2TAI are .m files and ran as shipped.
%
%TT2TDB and TDB2TT are always given deltaTTUT1, so getEOP is not consulted.
%Their clockLoc is a TIRS position in meters; pytcl takes SOFA's (east
%longitude, u, v in km), which the test derives from it.
%
%UPSTREAM BUG: the TT2TDB and TDB2TT MEX files convert clockLoc to km by
%dividing the caller's array in place (xyzClock=mxGetData(prhs[3]);
%xyzClock[0]/=1000; ...), so a variable passed to them is changed. Each call
%here gets a freshly built copy (fresh()); passing one variable to both calls
%put TDB2TT 2.1 microseconds off.
%
%UTC epochs on 1959-11-27 and in 2050 are dubious years to SOFA (before its
%1960 table start; past its horizon): the MATLAB functions warn and still
%return a value. 1960-01-01 and 1959-12-31 do not warn: SOFA takes the latter's
%offset from the next day, the table's first.
%'warned' records whether lastwarn changed.
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g. Scalars are 1x1. Files:
%  time_utc_chain.csv   UTC (Jul1,Jul2) -> TAI, TT, GPS and back from each
%  time_tai_tt_gps.csv  TAI (Jul1,Jul2) -> TT, GPS; TT -> TAI; GPS -> TAI
%  time_relativistic.csv TT -> TDB (deltaT, clock), TCG; TDB -> TT, TCB;
%                       TCG -> TT; TCB -> TDB
%  time_epochs.csv      Besselian and Julian epochs <-> two-part dates
%  time_cal2utc.csv     year,month,day,hour,minute,second -> UTC

if(~exist('OUTPUT_DIR','var')||~exist('MEX_DIR','var'))
    error('Set OUTPUT_DIR and MEX_DIR before running.');
end
addpath(MEX_DIR);

%The leap-second day 2016-12-31 has 86401 s; its quasi-JD fraction 86400.5/86401
%is inside the leap second. 1965 is in the pre-1972 drift ("rubber second")
%era. [0.25,2451545] and [2400000.5,57754] test the split.
utc=[2457754.5,0;
     2457753.5,0.5;
     2457753.5,86400.5/86401;
     2457753.5,86399/86401;
     2451545.0,0.25;
     0.25,2451545.0;
     2400000.5,57754.0;
     2439000.5,0.3;
     2441317.5,0;
     2441317.5,-1e-6;
     2460000.5,0.123456;
     2436934.5,0.5;
     2436900.5,0.5;
     2469807.5,0.7];

fid=fopen(fullfile(OUTPUT_DIR,'time_utc_chain.csv'),'w');
for i=1:size(utc,1)
    name=sprintf('utc%d',i-1);
    J=utc(i,:);
    lastwarn('');
    [a1,a2]=UTC2TAI(J(1),J(2));
    warned=~isempty(lastwarn);
    emit(fid,name,'utc',J);
    emit(fid,name,'warned',double(warned));
    emit(fid,name,'tai',[a1,a2]);
    [t1,t2]=UTC2TT(J(1),J(2));
    emit(fid,name,'tt',[t1,t2]);
    [g1,g2]=UTC2GPS(J(1),J(2));
    emit(fid,name,'gps',[g1,g2]);
    [b1,b2]=TAI2UTC(a1,a2);
    emit(fid,name,'utc_from_tai',[b1,b2]);
    [b1,b2]=TT2UTC(t1,t2);
    emit(fid,name,'utc_from_tt',[b1,b2]);
    [b1,b2]=GPS2UTC(g1,g2);
    emit(fid,name,'utc_from_gps',[b1,b2]);
end
fclose(fid);

tai=[2451545.0,0;
     2451545.0,0.5;
     0.5,2451545.0;
     2457754.5,37/86400;
     2400000.5,51544.25;
     2460000.5,-0.75;
     2469807.5,0.7];
fid=fopen(fullfile(OUTPUT_DIR,'time_tai_tt_gps.csv'),'w');
for i=1:size(tai,1)
    name=sprintf('tai%d',i-1);
    J=tai(i,:);
    emit(fid,name,'tai',J);
    [x1,x2]=TAI2TT(J(1),J(2));
    emit(fid,name,'tt',[x1,x2]);
    [x1,x2]=TT2TAI(J(1),J(2));
    emit(fid,name,'tai_from_tt_input',[x1,x2]);
    [x1,x2]=TAI2GPS(J(1),J(2));
    emit(fid,name,'gps',[x1,x2]);
    [x1,x2]=GPS2TAI(J(1),J(2));
    emit(fid,name,'tai_from_gps_input',[x1,x2]);
end
fclose(fid);

tt=[2451545.0,0;
    2453750.5,0.892482639;
    2457754.5,0.25;
    0.25,2457754.5;
    2443144.5,0.0003725;
    2460000.5,0.5;
    2469807.5,0.7];
deltaTs=[0,69.184];
%TIRS clock positions in meters: geocenter, a site on the equator at 90 E, and
%one at 40 N, 105 W, 1.6 km up.
clocks={[],[0;6378137;0],[-1.2662e6;-4.7255e6;4.0805e6]};
fid=fopen(fullfile(OUTPUT_DIR,'time_relativistic.csv'),'w');
idx=0;
for i=1:size(tt,1)
    J=tt(i,:);
    for dT=deltaTs
        for c=1:numel(clocks)
            name=sprintf('rel%d',idx);
            emit(fid,name,'jul',J);
            emit(fid,name,'deltaT',dT);
            emit(fid,name,'clock',clocks{c}.');
            if(isempty(clocks{c}))
                [x1,x2]=TT2TDB(J(1),J(2),dT);
                [y1,y2]=TDB2TT(J(1),J(2),dT);
            else
                [x1,x2]=TT2TDB(J(1),J(2),dT,fresh(clocks{c}));
                [y1,y2]=TDB2TT(J(1),J(2),dT,fresh(clocks{c}));
            end
            emit(fid,name,'tdb',[x1,x2]);
            emit(fid,name,'tt_from_tdb_input',[y1,y2]);
            idx=idx+1;
        end
    end
    name=sprintf('rel%d',idx);
    emit(fid,name,'jul',J);
    [x1,x2]=TT2TCG(J(1),J(2));
    emit(fid,name,'tcg',[x1,x2]);
    [x1,x2]=TCG2TT(J(1),J(2));
    emit(fid,name,'tt_from_tcg_input',[x1,x2]);
    [x1,x2]=TDB2TCB(J(1),J(2));
    emit(fid,name,'tcb',[x1,x2]);
    [x1,x2]=TCB2TDB(J(1),J(2));
    emit(fid,name,'tdb_from_tcb_input',[x1,x2]);
    idx=idx+1;
end
fclose(fid);

bessel=[1900,1950,1975.25,2000,2025.5,1799.9];
julian=[1900,2000,2000.5,2025.123,2100,1799.9];
dates=[2451545.0,0;
       2415020.31352,0;
       2433282.4235,0;
       2400000.5,60000.25;
       0.5,2460000.0];
fid=fopen(fullfile(OUTPUT_DIR,'time_epochs.csv'),'w');
for i=1:numel(bessel)
    name=sprintf('bes%d',i-1);
    [x1,x2]=BesselEpoch2TDB(bessel(i));
    emit(fid,name,'epoch',bessel(i));
    emit(fid,name,'tdb',[x1,x2]);
end
for i=1:numel(julian)
    name=sprintf('jep%d',i-1);
    [x1,x2]=JulEpoch2JulDate(julian(i));
    emit(fid,name,'epoch',julian(i));
    emit(fid,name,'jul',[x1,x2]);
end
for i=1:size(dates,1)
    name=sprintf('dat%d',i-1);
    emit(fid,name,'jul',dates(i,:));
    emit(fid,name,'bessel',TDB2BesselEpoch(dates(i,1),dates(i,2)));
    emit(fid,name,'julian',JulDate2JulEpoch(dates(i,1),dates(i,2)));
end
fclose(fid);

cal=[2017,1,1,0,0,0;
     2016,12,31,23,59,59.5;
     2016,12,31,23,59,60.5;
     2000,1,1,12,0,0;
     1965,7,15,6,30,12.25;
     1972,1,1,0,0,0;
     2024,2,29,18,45,33.123456;
     1980,1,6,0,0,0];
fid=fopen(fullfile(OUTPUT_DIR,'time_cal2utc.csv'),'w');
for i=1:size(cal,1)
    name=sprintf('cal%d',i-1);
    C=cal(i,:);
    [x1,x2]=Cal2UTC(C(1),C(2),C(3),C(4),C(5),C(6));
    emit(fid,name,'cal',C);
    emit(fid,name,'utc',[x1,x2]);
end
fclose(fid);

function y=fresh(x)
    %A new array, so the MEX's in-place change cannot reach x.
    y=zeros(size(x));
    y(:)=x(:);
end

function emit(fid,name,key,M)
    fprintf(fid,'%s,%s,%d,%d',name,key,size(M,1),size(M,2));
    M=M.';
    for v=M(:).'
        fprintf(fid,',%.17g',v);
    end
    fprintf(fid,'\n');
end
