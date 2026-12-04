%CAPTURE_SPHER_HARMONIC_EVAL Capture MATLAB TCL reference values for
%spherHarmonicEval, ported as spher_harmonic_eval in
%pytcl/gravity/spherical_harmonics.py.
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f, with no
%spherHarmonicEval MEX on the path, so the .m file is what ran. Always
%called with three outputs, as the port always computes all three.
%
%spher_harmonic_eval_coeffs.csv: one row per coefficient: set (1 real,
%2 complex), n, m, real(C), imag(C), real(S), imag(S).
%
%spher_harmonic_eval.csv: one row per evaluated point: case, coefficient
%set, number of point rows (3, or 2 for the terrain form), whether a and c
%were passed (0 means MATLAB's defaults), a, c, systemType, spherDerivs,
%algorithm, the point (r, azimuth, angle; r is 1 for the terrain form),
%then V, the 3 gradient entries and the 9 Hessian entries (column-major),
%real parts then imaginary parts. All points of a case went to MATLAB in
%one call, in row order, so the range/latitude reuse path is exercised.
%%.17g throughout.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

M=8;
numCoeffs=(M+1)*(M+2)/2;
CSet=cell(2,1);SSet=cell(2,1);
CR=zeros(numCoeffs,1);SR=zeros(numCoeffs,1);
CI=zeros(numCoeffs,1);SI=zeros(numCoeffs,1);
for n=0:M
    for m=0:n
        idx=n*(n+1)/2+m+1;
        CR(idx)=sin(3*n+2*m+1)*0.6^n;
        CI(idx)=cos(2*n-m+0.5)*0.6^n;
        if(m>0)
            SR(idx)=cos(5*n+m)*0.6^n;
            SI(idx)=sin(n+4*m)*0.6^n;
        end
    end
end
CR(1)=1;
CSet{1}=CR;SSet{1}=SR;
CSet{2}=CR+1i*CI;SSet{2}=SR+1i*SI;

fid=fopen(fullfile(OUTPUT_DIR,'spher_harmonic_eval_coeffs.csv'),'w');
for set=1:2
    for n=0:M
        for m=0:n
            idx=n*(n+1)/2+m+1;
            fprintf(fid,'%.17g',set);
            fprintf(fid,',%.17g',[n,m,real(CSet{set}(idx)),imag(CSet{set}(idx)),real(SSet{set}(idx)),imag(SSet{set}(idx))]);
            fprintf(fid,'\n');
        end
    end
end
fclose(fid);

%Latitudes include 89.5 and -89.9 degrees (Pines' method under algorithm
%0) and the pole itself; the first three points share range and latitude.
ptsAll=[1.3,1.3,1.3,1.1,1.3,1.3,1.3,1.3,1.3;
        0.7,1.9,-2.5,0.7,0.2,0.0,0.5,2.0,1.0;
        0.4,0.4,0.4,0.4,-1.1,0.0,deg2rad(89.5),deg2rad(-89.9),pi/2];
%Legendre's method alone is singular at the pole.
ptsNoPole=ptsAll(:,1:end-1);
a=1.2;c=2.5;

fid=fopen(fullfile(OUTPUT_DIR,'spher_harmonic_eval.csv'),'w');
caseNum=0;
for set=1:2
    for systemType=[0,2]
        for spherDerivs=[false,true]
            for algorithm=0:2
                if(algorithm==1)
                    pts=ptsNoPole;
                else
                    pts=ptsAll;
                end
                if(systemType==2)
                    pts(3,:)=pi/2-pts(3,:);
                end
                caseNum=caseNum+1;
                [V,gradV,HessV]=spherHarmonicEval(CSet{set},SSet{set},pts,a,c,systemType,spherDerivs,[],algorithm);
                writeRows(fid,caseNum,set,3,1,a,c,systemType,spherDerivs,algorithm,pts,V,gradV,HessV);
            end
        end
    end
end

%Terrain form: 2-row points, a=c=1 by default.
caseNum=caseNum+1;
pts=ptsNoPole(2:3,:);
[V,gradV,HessV]=spherHarmonicEval(CSet{1},SSet{1},pts);
writeRows(fid,caseNum,1,2,0,1,1,0,false,0,[ones(1,size(pts,2));pts],V,gradV,HessV);

%Default a and c (EGM2008 semi-major axis and GM) at Earth-scale ranges.
caseNum=caseNum+1;
pts=ptsAll;
pts(1,:)=pts(1,:)*Constants.EGM2008SemiMajorAxis;
[V,gradV,HessV]=spherHarmonicEval(CSet{1},SSet{1},pts);
writeRows(fid,caseNum,1,3,0,Constants.EGM2008SemiMajorAxis,Constants.EGM2008GM,0,false,0,pts,V,gradV,HessV);
fclose(fid);

function writeRows(fid,caseNum,set,numRows,acGiven,a,c,systemType,spherDerivs,algorithm,pts,V,gradV,HessV)
    for k=1:size(pts,2)
        H=HessV(:,:,k);
        vals=[caseNum,set,numRows,acGiven,a,c,systemType,spherDerivs,algorithm,pts(:,k)',...
              real(V(k)),real(gradV(:,k))',real(H(:))',imag(V(k)),imag(gradV(:,k))',imag(H(:))'];
        fprintf(fid,'%.17g',vals(1));
        fprintf(fid,',%.17g',vals(2:end));
        fprintf(fid,'\n');
    end
end
