%CAPTURE_JPL_EPHEM Capture MATLAB TCL reference values for readJPLEphem
%(pytcl.astronomical.ephemerides.DEEphemeris).
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f; readJPLEphem is a
%.m file and ran as shipped. It reads JPL's raw binary ephemeris files, not
%the SPICE .bsp kernels pytcl reads; the capture used DE440t,
%linux_p1550p2650.440t from
%https://ssd.jpl.nasa.gov/ftp/eph/planets/Linux/de440t/ (112,720,608 bytes,
%last modified 2021-03-04), whose path is given as EPHEM_FILE. pytcl reads
%the same ephemeris from NAIF's de440.bsp. Units are AU and AU/day
%(units=1).
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g. jpl_ephem.csv: tdb (two-part Julian dates, one row per epoch), and per
%object/center pair a 6xN matrix of [position; velocity] at those epochs.

if(~exist('OUTPUT_DIR','var')||~exist('EPHEM_FILE','var'))
    error('Set OUTPUT_DIR and EPHEM_FILE before running.');
end

%TDB epochs: J2000, 2025-01-01, 1600-01-01, 2600-01-01 and a fractional day.
tdb=[2451545.0,0;
     2460676.5,0;
     2305447.5,0;
     2670690.5,0;
     2455197.5,0.3141592653589793];
%[object, center]: Mercury, Venus, Earth, Mars, Jupiter, Neptune, Moon, Sun
%and the Earth-Moon barycenter, each from the solar system barycenter (12),
%and the Moon from the Earth.
pairs=[1,12; 2,12; 3,12; 4,12; 5,12; 8,12; 10,12; 11,12; 13,12; 10,3];

fid=fopen(fullfile(OUTPUT_DIR,'jpl_ephem.csv'),'w');
writeQ(fid,'epochs','tdb',tdb);
for k=1:size(pairs,1)
    PV=zeros(6,size(tdb,1));
    for t=1:size(tdb,1)
        PV(:,t)=readJPLEphem(tdb(t,1),tdb(t,2),pairs(k,1),pairs(k,2),1,EPHEM_FILE);
    end
    writeQ(fid,sprintf('obj%d_ctr%d',pairs(k,1),pairs(k,2)),'pv',PV);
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
