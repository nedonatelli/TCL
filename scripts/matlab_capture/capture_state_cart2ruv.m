%CAPTURE_STATE_CART2RUV Capture MATLAB TCL reference values for
%stateCart2Ruv, ported as state_cart2ruv in
%pytcl/coordinate_systems/conversions/uv.py.
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. state_cart2ruv.csv
%holds one 9-element Cartesian state per column of rows 1-9 and the
%matching r-u-v state in rows 10-18 (%.17g); the 6-element case is the
%first six rows of each, which stateCart2Ruv computes identically.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

x=[100,-60,200,-3,12,160,108,-116,2;
   1e3,2e3,8e3,50,-20,-300,4,1,-2;
   -40,5,30,1,-1,0.5,0.1,0.2,-0.3;
   0,0,500,10,-10,3,0,0,1;
   2e4,-1e4,3e4,-150,220,-80,-9,3,7]';
out=[x;stateCart2Ruv(x)];
fid=fopen(fullfile(OUTPUT_DIR,'state_cart2ruv.csv'),'w');
for r=1:size(out,1)
    fprintf(fid,'%.17g',out(r,1));
    fprintf(fid,',%.17g',out(r,2:end));
    fprintf(fid,'\n');
end
fclose(fid);
