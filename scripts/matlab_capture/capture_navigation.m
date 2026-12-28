%CAPTURE_NAVIGATION Capture MATLAB TCL reference values for the Navigation
%functions matched by pytcl.navigation:
%  directGeodeticProb, indirectGeodeticProb    geodesy.direct_geodetic,
%                                              geodesy.inverse_geodetic
%  directRhumbProblem, indirectRhumbProblem    rhumb.direct_rhumb,
%                                              rhumb.indirect_rhumb
%  directRhumbSpherProblem,                    rhumb.direct_rhumb_spherical,
%  indirectRhumbSpherProblem                   rhumb.indirect_rhumb_spherical
%  rhumbIntersect                              rhumb.rhumb_intersect
%  greatCircleAzimuth, greatCircleDistance,    great_circle.great_circle_inverse,
%  greatCircleIntersect                        great_circle.great_circle_distance,
%                                              great_circle.great_circle_intersect
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. All are .m files and
%ran as shipped. Every call passes its algorithm, radius and ellipsoid
%explicitly (WGS84: a=6378137, f=1/298.257223563, except the prolate pinv
%cases), so no defaults are consulted. directRhumbProblem uses algorithm 0
%(Carlton, its default; pytcl has no counterpart to the approximate algorithm
%1); indirectRhumbProblem uses height 0. An empty rhumbIntersect result (no
%intersection) is written as a 0x0 quantity.
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g. Scalars are 1x1. Files:
%  nav_geodetic.csv      geodesic direct (dir*) and indirect (inv*)
%  nav_rhumb.csv         ellipsoidal and spherical rhumb direct/indirect
%  nav_great_circle.csv  azimuth, distance, intersect
%  nav_rhumb_intersect.csv rhumbIntersect

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

a=6378137;
f=1/298.257223563;
r=6371000;
d=pi/180;

%[lat1,lon1,lat2,lon2] in degrees: short, long, equatorial, meridional,
%dateline crossing, high latitude, and two nearly antipodal pairs.
pairs=[ 40,-74, 40.5,-73;
        51.5,0, -33.9,151.2;
        0,0, 0,90;
        10,20, 60,20;
        35,179, 36,-178;
        80,-10, 82,150;
        30,0, -29.9,179.8;
        0,0, 0.5,179.7];
%Geodesic indirects add: the same point; a pole; an equatorial pair past the
%(1-f)*pi longitude where the geodesic leaves the equator; and two
%lat2 = -lat1 nearly antipodal pairs on which MATLAB's iteration fails.
gpairs=[pairs;
        -45,60, -45,60;
        90,0, 10,40;
        0,0, 0,179.5;
        0.1,0, -0.1,179.4;
        2.4189701103227047e-05,0, -2.4189701103227047e-05,179.98097007312074];
%[lat,lon,az(deg),dist(m)] for the geodesic directs.
gdirects=[ 40,-74, 45, 1e5;
           51.5,0, 135, 1.2e7;
           0,0, 90, 1e7;
           10,20, 0, 5e6;
           -60,170, 270, 3e6;
           85,30, 10, 4e5;
           20,-100, 300, 2e7;
           90,0, 120, 5e6];
fid=fopen(fullfile(OUTPUT_DIR,'nav_geodetic.csv'),'w');
for k=1:size(gpairs,1)
    p=gpairs(k,:)*d;
    [az1,dist,az2]=indirectGeodeticProb(p(1:2).',p(3:4).',a,f);
    name=sprintf('inv%d',k);
    writeQ(fid,name,'in',p);
    writeQ(fid,name,'az1',az1);
    writeQ(fid,name,'dist',dist);
    writeQ(fid,name,'az2',az2);
end
%On a prolate ellipsoid (f=-1/300), lat2 = -lat1 pairs at the longitude
%differences where MATLAB's nearly antipodal branch runs; inputs in radians.
ppairs=[-0.017453292519943295,0, 0.017453292519943295,3.1311220896737777;
        -0.17453292519943295,0, 0.17453292519943295,0.010312287251727082];
for k=1:size(ppairs,1)
    p=ppairs(k,:);
    [az1,dist,az2]=indirectGeodeticProb(p(1:2).',p(3:4).',a,-1/300);
    name=sprintf('pinv%d',k);
    writeQ(fid,name,'in',p);
    writeQ(fid,name,'az1',az1);
    writeQ(fid,name,'dist',dist);
    writeQ(fid,name,'az2',az2);
end
for k=1:size(gdirects,1)
    p=gdirects(k,:);
    in=[p(1)*d,p(2)*d,p(3)*d,p(4)];
    [latLon,azEnd]=directGeodeticProb(in(1:2).',in(3),in(4),a,f);
    name=sprintf('dir%d',k);
    writeQ(fid,name,'in',in);
    writeQ(fid,name,'latLon',latLon.');
    writeQ(fid,name,'azEnd',azEnd);
end
fclose(fid);

%Rhumb directs stay short of the pole. 270 degrees is due west written outside
%[-pi, pi]; 89.9999 degrees is just outside MATLAB's east-west branch.
rdirects=[ 40,-74, 45, 1e5;
           51.5,0, 135, 3e6;
           0,0, 90, 1e7;
           10,20, 0, 5e6;
           -60,170, 270, 3e6;
           30,-40, 89.9999, 2e6;
           -20,100, 200, 4e6];
fid=fopen(fullfile(OUTPUT_DIR,'nav_rhumb.csv'),'w');
for k=1:size(rdirects,1)
    p=rdirects(k,:);
    in=[p(1)*d,p(2)*d,p(3)*d,p(4)];
    name=sprintf('rdir%d',k);
    writeQ(fid,name,'in',in);
    writeQ(fid,name,'carlton',directRhumbProblem(in(1:2).',in(3),in(4),0,a,f).');
    writeQ(fid,name,'spher',directRhumbSpherProblem(in(1:2).',in(3),in(4),r).');
end
for k=1:size(pairs,1)
    p=pairs(k,:)*d;
    name=sprintf('rinv%d',k);
    writeQ(fid,name,'in',p);
    [az,dist]=indirectRhumbProblem(p(1:2).',p(3:4).',0,true,a,f);
    writeQ(fid,name,'az',az);
    writeQ(fid,name,'dist',dist);
    [az,dist]=indirectRhumbSpherProblem(p(1:2).',p(3:4).',r);
    writeQ(fid,name,'sphAz',az);
    writeQ(fid,name,'sphDist',dist);
end
fclose(fid);

fid=fopen(fullfile(OUTPUT_DIR,'nav_great_circle.csv'),'w');
for k=1:size(pairs,1)
    p=pairs(k,:)*d;
    name=sprintf('gc%d',k);
    writeQ(fid,name,'in',p);
    [azS,azE]=greatCircleAzimuth(p(1:2).',p(3:4).',2);
    writeQ(fid,name,'azStart',azS);
    writeQ(fid,name,'azEnd',azE);
    writeQ(fid,name,'dist',greatCircleDistance(p(1:2).',p(3:4).',r,0));
end
%[lat1,lon1,az1,lat2,lon2,az2] in degrees.
gcx=[ 0,0,45, 0,10,-45;
      40,-74,90, 35,-80,30;
      10,20,10, 15,30,300;
      -30,150,200, -35,160,250;
      60,0,120, 50,20,80];
for k=1:size(gcx,1)
    p=gcx(k,:)*d;
    name=sprintf('gcx%d',k);
    writeQ(fid,name,'in',p);
    [latLon,sAX,sCX]=greatCircleIntersect(p(3),p(6),p(1:2).',p(4:5).',r,false);
    writeQ(fid,name,'latLon',latLon.');
    writeQ(fid,name,'sAX',sAX);
    writeQ(fid,name,'sCX',sCX);
end
fclose(fid);

fid=fopen(fullfile(OUTPUT_DIR,'nav_rhumb_intersect.csv'),'w');
%rx6 has parallel headings and rx7 lines that meet only backward (neither
%intersects); rx8 meets east of the antimeridian, past +180 degrees from
%sensor 1.
rx=[ 0,0,45, 0,10,-45;
     40,-74,90, 35,-80,30;
     10,20,10, 15,30,300;
     -30,150,200, -35,160,250;
     60,0,120, 50,20,80;
     0,0,45, 0,10,45;
     10,170,80, 12,-170,100;
     0,175,45, 12,-175,180];
for k=1:size(rx,1)
    p=rx(k,:)*d;
    name=sprintf('rx%d',k);
    writeQ(fid,name,'in',p);
    writeQ(fid,name,'latLon',rhumbIntersect(p(3),p(6),p(1:2).',p(4:5).',a,f).');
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
