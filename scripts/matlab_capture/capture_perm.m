%CAPTURE_PERM Capture MATLAB TCL reference values for perm (the matrix
%permanent), ported as matrix_permanent in
%pytcl/mathematical_functions/combinatorics/combinatorics.py.
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. Each row of
%perm.csv is: m, n, 1 if skip lists were passed (perm then uses Ryser's
%algorithm even when they are all false) else 0, number of skipped rows,
%number of skipped columns,
%real and imaginary parts of the permanent, then the skipped row indices
%and skipped column indices (1-based), then the m*n entries of A in
%column-major order, real parts then imaginary parts. %.17g throughout, so
%the test rebuilds A exactly rather than regenerating it.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

fid=fopen(fullfile(OUTPUT_DIR,'perm.csv'),'w');
%Square matrices (PERMAN) and rectangular ones (Ryser), real.
shapes=[1,1;2,2;3,3;4,4;5,5;6,6;7,7;8,8;2,3;3,5;5,3;4,7;6,4];
for k=1:size(shapes,1)
    m=shapes(k,1);n=shapes(k,2);
    [I,J]=ndgrid(1:m,1:n);
    A=sin(7*I+3*J+k)+0.5*cos(I.*J);
    writeCase(fid,A,[],[]);
end
%Complex square and rectangular.
for shape=[3,3;4,4;3,5]'
    m=shape(1);n=shape(2);
    [I,J]=ndgrid(1:m,1:n);
    A=cos(2*I-J)+1i*sin(I+2*J);
    writeCase(fid,A,[],[]);
end
%perm.m example 2: skip lists on magic(12)(:,1:4); both orientations.
A=magic(12);A=A(1:12,1:4);
r=false(12,1);c=false(4,1);r(3)=true;c([1,4])=true;
writeCase(fid,A,r,c);
writeCase(fid,A',c,r);
%Skip lists on a square matrix (Ryser path), and all-false lists.
[I,J]=ndgrid(1:6,1:6);A=sin(I-2*J)+1;
r=false(6,1);c=false(6,1);r([2,5])=true;c(3)=true;
writeCase(fid,A,r,c);
writeCase(fid,A,false(6,1),false(6,1));
fclose(fid);

function writeCase(fid,A,r,c)
    [m,n]=size(A);
    given=~(isempty(r)&&isempty(c));
    if(~given)
        v=perm(A);
        rs=[];cs=[];
    else
        v=perm(A,r,c);
        rs=find(r)';cs=find(c)';
    end
    vals=[m,n,given,numel(rs),numel(cs),real(v),imag(v),rs,cs,real(A(:))',imag(A(:))'];
    fprintf(fid,'%.17g',vals(1));
    fprintf(fid,',%.17g',vals(2:end));
    fprintf(fid,'\n');
end
