%CAPTURE_TRIA Capture MATLAB TCL reference values for tria, ported as tria
%in pytcl/mathematical_functions/basic_matrix/decompositions.py.
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. tria.csv holds
%one case per block of rows: a header row [n, m], the n x m input A (n
%rows) and the n x min(n, m) factor S = tria(A) (n rows), %.17g, every
%row zero-padded to max(n, m) entries. The inputs are fixed matrices with
%mixed signs so that QR produces negative diagonal entries for the sign
%normalization to act on. A single-column A is not captured: tria.m
%errors on it ("logical indices ... outside of the array bounds"), since
%diag of its n x 1 factor builds an n x n matrix instead of extracting
%the diagonal.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

cases={[2,5;1,3], ...
       [-3,1,4;1,-5,9;2,6,-5], ...
       [1,-2,3,0.5,-1;4,0.25,-6,2,3;-7,8,1,-1,2], ...
       [2,-1;-1,3;4,1;0.5,-2]};
fid=fopen(fullfile(OUTPUT_DIR,'tria.csv'),'w');
for c=1:numel(cases)
    A=cases{c};
    [n,m]=size(A);
    S=tria(A);
    w=max(n,m);
    fprintf(fid,'%d,%d',n,m);
    fprintf(fid,',%.17g',zeros(1,w-2));
    fprintf(fid,'\n');
    for blk={A,S}
        M=blk{1};
        P=zeros(n,w);
        P(:,1:size(M,2))=M;
        for r=1:n
            fprintf(fid,'%.17g',P(r,1));
            fprintf(fid,',%.17g',P(r,2:end));
            fprintf(fid,'\n');
        end
    end
end
fclose(fid);
