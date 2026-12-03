%CAPTURE_CART2ELLIPSE Capture MATLAB TCL reference values for
%Cart2Ellipse algorithm 2 (Fukushima's method), ported as
%ecef2geodetic(method='fukushima') in
%pytcl/coordinate_systems/conversions/geodetic.py.
%
%Rows are surface-to-GEO and deep-interior points on WGS84 and at f=1/50,
%plus points within 60*e2*a of the center. Points with z=0 are left out:
%there MATLAB can return alt=-b (see the pytcl docstring), which the port
%deliberately does not reproduce.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

a=Constants.WGS84SemiMajorAxis;
fid=fopen(fullfile(OUTPUT_DIR,'cart2ellipse_fukushima.csv'),'w');
for f=[Constants.WGS84Flattening,1/50]
    e2=2*f-f^2;
    b=a*(1-f);
    pts=[];
    for latDeg=[-89.5,-60,-30,-5,5,30,45,60,89.5]
        for h=[-6.3e6,-3e6,-1e6,-1e4,0,1e4,1e5,1e6,3.6e7]
            lat=deg2rad(latDeg);
            lon=0.7;
            N=a/sqrt(1-e2*sin(lat)^2);
            pts(:,end+1)=[(N+h)*cos(lat)*cos(lon);(N+h)*cos(lat)*sin(lon);(N*(1-e2)+h)*sin(lat)]; %#ok<SAGROW>
        end
    end
    dirs=[0.6,-0.48,0.64;0.2,0.3,-0.9;0,0,1;0,0,-1;0.999,0,0.0447;0.0447,0,0.999]';
    dirs=dirs./vecnorm(dirs);
    for r=[1e-3,1,16,1e3,0.5*e2*a,e2*a,3*e2*a,10*e2*a,60*e2*a]
        pts=[pts,r*dirs]; %#ok<AGROW>
    end
    out=Cart2Ellipse(pts,2,a,f);
    for k=1:size(pts,2)
        fprintf(fid,'%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n',f,pts(:,k),out(:,k));
    end
end
fclose(fid);
disp('capture_cart2ellipse done');
