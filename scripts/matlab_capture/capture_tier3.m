%CAPTURE_TIER3 Capture MATLAB TCL reference values for the special-function,
%polynomial and matrix routines matched by:
%  JacobiEllipticFuncVals   jacobi_elliptic
%  NALegendreCosRat         na_legendre_cos_rat
%  normHelmholtz            norm_helmholtz
%  wrapRange                wrap_to_range
%  MarcumQ                  marcum_q
%  Debye                    debye
%  cholSemiDef              chol_semi_def
%  nullspace                null_space
%  totalLeastSquares        total_least_squares
%  commutationMatrix        commutation_matrix
%  duplicationMatrix        duplication_matrix
%  eliminationMatrix        elimination_matrix
%  BellNumber               bell_number
%  CatalanNumber            catalan_number
%  subfactorial             subfactorial
%  getNextPermutation       next_permutation
%  triangleArea             triangle_area
%  NMEAChecksum             nmea_checksum
%  calcNEES                 nees
%  calcRMSE                 rmse
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. No MEX file is
%involved: wrapRange, NALegendreCosRat, normHelmholtz and matrixRank have
%.cpp sources but no compiled MEX in 0_Compiled_Code, so the .m files run.
%The script asserts that each of those resolves to a .m file.
%
%The combinatorics, triangleArea, NMEAChecksum, calcNEES and calcRMSE
%sections also ran as .m (none has a compiled MEX); the script asserts that
%each resolves to a .m file.
%
%Upstream defect found: nullspace([1,2,3]) errors (matrixRank.m line 41, see
%the assertion in the nullspace section), so no single-row case is captured.
%
%Required workspace variable: OUTPUT_DIR.
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g. Scalars are 1x1. Files:
%  tier3_jacobi.csv            m; x -> sn, cn, dn
%  tier3_na_legendre.csv       theta, M, scal -> P, dP, d2P ((M+1)x(M+1), zero above n)
%  tier3_norm_helmholtz.csv    u, M, scal -> H, dH, d2H, d3H
%  tier3_wrap_range.csv        lo, hi; vals -> out
%  tier3_marcum_q.csv          mu, alpha, beta -> Q, oneMinus (returnOneMinus), warned
%  tier3_debye.csv             n; x -> raw integral int_0^x t^n/(exp(t)-1) dt
%  tier3_chol_semi_def.csv     A -> lower, upper (default method 0)
%  tier3_nullspace.csv         A -> R, L (default rank algorithm), R3, L3 (algorithm 3)
%  tier3_tls.csv               A, b -> X, E0, R0
%  tier3_matrix_ops.csv        commutationMatrix, duplicationMatrix, eliminationMatrix
%  tier3_combinatorics.csv     n -> BellNumber, CatalanNumber(n), subfactorial
%  tier3_permutations.csv      N -> full getNextPermutation sequence (rows)
%  tier3_triangle_area.csv     v1, v2, v3 -> A, Apos (onlyPositive)
%  tier3_nmea.csv              sentence (char codes) -> checksum (char codes, empty if [])
%  tier3_nees_rmse.csv         xTrue, xEst, PEst (3-D arrays as xDim x N*S, column
%                              n+N*s) -> calcNEES, calcRMSE

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

for nm={'wrapRange','NALegendreCosRat','normHelmholtz','matrixRank',...
        'BellNumber','CatalanNumber','subfactorial','getNextPermutation',...
        'triangleArea','NMEAChecksum','calcNEES','calcRMSE'}
    if(exist(nm{1},'file')~=2)
        error('%s did not resolve to an .m file (exist=%d).',nm{1},exist(nm{1},'file'));
    end
end

%% JacobiEllipticFuncVals
xs=[-5,-3,-1,-0.5,0,1e-8,0.3,0.7,1,2,5];
ms=[0,0.1,0.5,0.9,0.999,1-1e-9,1,-0.5,-3,1.5,4];
fid=fopen(fullfile(OUTPUT_DIR,'tier3_jacobi.csv'),'w');
for k=1:numel(ms)
    [sn,cn,dn]=JacobiEllipticFuncVals(xs,ms(k));
    name=sprintf('jac%d',k-1);
    emit(fid,name,'m',ms(k));
    emit(fid,name,'x',xs);
    emit(fid,name,'sn',sn);
    emit(fid,name,'cn',cn);
    emit(fid,name,'dn',dn);
end
fclose(fid);

%% NALegendreCosRat
cases=[0.3,0,1; 0.3,1,1; 0.3,5,1; 1.0,12,1; pi/2,12,1; 2.5,12,1;
       pi-0.05,12,1; 1e-3,12,1; 0.7,40,1; 0.7,60,1e-280; 1.2,60,1e-280;
       2.9,60,1e-100];
fid=fopen(fullfile(OUTPUT_DIR,'tier3_na_legendre.csv'),'w');
for k=1:size(cases,1)
    th=cases(k,1);M=cases(k,2);scal=cases(k,3);
    [P,dP,d2P]=NALegendreCosRat(th,M,scal);
    name=sprintf('nal%d',k-1);
    emit(fid,name,'args',[th,M,scal]);
    emit(fid,name,'P',clusterToMat(P,M));
    emit(fid,name,'dP',clusterToMat(dP,M));
    emit(fid,name,'d2P',clusterToMat(d2P,M));
end
fclose(fid);

%% normHelmholtz
cases=[-0.9,0,1; 0.3,1,1; 0.7047,3,1; 0.7047,12,1; 0,12,1; 1,12,1;
       -1,12,1; 0.5,40,1; -0.3,40,1e-100; 0.95,50,1e-100];
fid=fopen(fullfile(OUTPUT_DIR,'tier3_norm_helmholtz.csv'),'w');
for k=1:size(cases,1)
    u=cases(k,1);M=cases(k,2);scal=cases(k,3);
    [H,dH,d2H,d3H]=normHelmholtz(u,M,scal);
    name=sprintf('nh%d',k-1);
    emit(fid,name,'args',[u,M,scal]);
    emit(fid,name,'H',clusterToMat(H,M));
    emit(fid,name,'dH',clusterToMat(dH,M));
    emit(fid,name,'d2H',clusterToMat(d2H,M));
    emit(fid,name,'d3H',clusterToMat(d3H,M));
end
fclose(fid);

%% wrapRange (mirrorWrap=false)
ranges=[-pi,pi; 0,360; -180,180; 0,1; -1.5,2.5; 10,10.5; 0,2*pi];
fid=fopen(fullfile(OUTPUT_DIR,'tier3_wrap_range.csv'),'w');
for k=1:size(ranges,1)
    lo=ranges(k,1);hi=ranges(k,2);w=hi-lo;
    vals=[lo,hi,lo+w/3,hi-eps(hi),hi+eps(hi),lo+eps(lo),lo-eps(max(abs(lo),1)),...
          lo-1e-14,hi+1e-14,lo-w,hi+w,lo-7.3*w,hi+12.9*w,0,1e6,-1e6,1e15,...
          -1e15,0.5*(lo+hi),Inf,-Inf,NaN];
    out=wrapRange(vals,lo,hi);
    name=sprintf('wr%d',k-1);
    emit(fid,name,'range',[lo,hi]);
    emit(fid,name,'vals',vals);
    emit(fid,name,'out',out);
end
fclose(fid);

%% MarcumQ (integer orders; the pytcl overlap)
mus=[1,2,5,20];
alphas=[0,0.5,2,5,10,30,100,200,1000];
deltas=[-8,-3,0,3,6,10,15,20,30,40];
rows=zeros(0,3);
for mu=mus
    for alpha=alphas
        for d=deltas
            beta=alpha+d;
            if(alpha==0)
                beta=abs(d);
            end
            if(beta<0)
                continue;
            end
            rows(end+1,:)=[mu,alpha,beta]; %#ok<AGROW>
        end
    end
end
rows=unique(rows,'rows');
%alpha>0 with beta=0, and tiny/large beta at alpha=0.
rows=[rows;1,2,0;3,10,0;1,0,0;4,0,0;1,0,1e-3;3,0,60];
numRows=size(rows,1);
Q=zeros(1,numRows);
oneMinus=zeros(1,numRows);
warned=zeros(1,numRows);
for k=1:numRows
    lastwarn('');
    Q(k)=MarcumQ(rows(k,1),rows(k,2),rows(k,3));
    w1=~isempty(lastwarn());
    lastwarn('');
    oneMinus(k)=MarcumQ(rows(k,1),rows(k,2),rows(k,3),true);
    warned(k)=w1||~isempty(lastwarn());
end
fid=fopen(fullfile(OUTPUT_DIR,'tier3_marcum_q.csv'),'w');
emit(fid,'grid','mu',rows(:,1).');
emit(fid,'grid','alpha',rows(:,2).');
emit(fid,'grid','beta',rows(:,3).');
emit(fid,'grid','Q',Q);
emit(fid,'grid','oneMinus',oneMinus);
emit(fid,'grid','warned',warned);
fclose(fid);

%% Debye (kind 1; MATLAB returns the raw integral)
dx=[0,1e-6,1e-3,0.1,0.5,1,2,5,10,30,100,700,-0.5,-3,-20];
ns=[1,2,3,4,5,8,12];
fid=fopen(fullfile(OUTPUT_DIR,'tier3_debye.csv'),'w');
for n=ns
    name=sprintf('debye%d',n);
    emit(fid,name,'n',n);
    emit(fid,name,'x',dx);
    emit(fid,name,'raw',Debye(dx,n));
end
fclose(fid);

%% cholSemiDef (default method 0)
B5=sin((1:5)'*(1:5)+1);
Bd=[1,0;2,1;0,3;1,1];
B3=[1,0;2,1;0,3];
chol_cases={'pd1',[2];
            'zero1',[0];
            'pd3',[4,2,0.6;2,5,1;0.6,1,3];
            'pivot2',[0.1,0.2;0.2,1];
            'pd5',B5*B5'+0.1*eye(5);
            'hilb6',hilb(6);
            'hilb10',hilb(10);
            'rank2of4',Bd*Bd';
            'rank2of3',B3*B3';
            'rank1of3',[1;2;3]*[1,2,3];
            'zero3',zeros(3);
            'lead_zero',[0,0;0,1];
            'neg_tiny',B3*B3'-1e-14*eye(3);
            'indef_diag',[1,0;0,-1];
            'indef_2',[2,3;3,1]};
fid=fopen(fullfile(OUTPUT_DIR,'tier3_chol_semi_def.csv'),'w');
for k=1:size(chol_cases,1)
    A=chol_cases{k,2};
    name=chol_cases{k,1};
    emit(fid,name,'A',A);
    emit(fid,name,'lower',cholSemiDef(A,'lower'));
    emit(fid,name,'upper',cholSemiDef(A,'upper'));
end
fclose(fid);

%% nullspace
Bn=[1,2;0,1;3,1;1,1;2,0;0,2];
Cn=[1,0,2,1;0,1,1,3;1,1,0,2];
null_cases={'wide',[9,7,6,12;4,14,15,1];
            'rank1',[4,3;8,6];
            'r2_3x5',[1,2;0,1;3,1]*[1,0,2,1,0;0,1,1,2,3];
            'r2_4x4',Bd*[1,2,0,1;0,1,1,3];
            'full_tall',sin((1:5)'*(1:3));
            'tall_defect',[Bn(:,1:2),Bn(:,1)+2*Bn(:,2)]*Cn(:,1:4);
            'zeros',zeros(2,3);
            'near_tol',diag([1,3e-16])};
fid=fopen(fullfile(OUTPUT_DIR,'tier3_nullspace.csv'),'w');
for k=1:size(null_cases,1)
    A=null_cases{k,2};
    name=null_cases{k,1};
    [R,L]=nullspace(A);
    [R3,L3]=nullspace(A,3);
    emit(fid,name,'A',A);
    emit(fid,name,'R',R);
    emit(fid,name,'L',L);
    emit(fid,name,'R3',R3);
    emit(fid,name,'L3',L3);
end
fclose(fid);

%matrixRank.m line 41 does s=diag(S); for a single-row (or single-column) A
%the SVD's S is a vector, diag() of a vector builds a diagonal matrix, and
%nullspace then fails. Assert the failure so a changed tree is noticed.
try
    nullspace([1,2,3]);
    error('nullspace of a single row unexpectedly succeeded.');
catch err
    if(~strcmp(err.message,'Colon operands must be real scalars.'))
        rethrow(err);
    end
end

%% totalLeastSquares (single right-hand side, no weights)
tls_cases={'line6',[1:6;ones(1,6)]',[2.1,2.9,4.1,5.2,5.8,7.1]';
           'three10',sin((1:10)'*(1:3)*0.7+0.3),sin((1:10)'*(1:3)*0.7+0.3)*[1;-2;0.5]+0.05*cos((1:10)'*1.9);
           'sq3',[4,1,0;1,3,1;0,1,2],[1;2;3];
           'two8',cos((1:8)'*(1:2)*0.4),cos((1:8)'*(1:2)*0.4)*[0.5;1.5]+0.2*sin((1:8)'*2.3);
           'exact5',sin((1:5)'*(1:2)),sin((1:5)'*(1:2))*[1;2]};
fid=fopen(fullfile(OUTPUT_DIR,'tier3_tls.csv'),'w');
for k=1:size(tls_cases,1)
    A=tls_cases{k,2};b=tls_cases{k,3};
    name=tls_cases{k,1};
    [X,E0,R0]=totalLeastSquares(A,b);
    emit(fid,name,'A',A);
    emit(fid,name,'b',b);
    emit(fid,name,'X',X);
    emit(fid,name,'E0',E0);
    emit(fid,name,'R0',R0);
end
fclose(fid);

%% commutationMatrix, duplicationMatrix, eliminationMatrix
fid=fopen(fullfile(OUTPUT_DIR,'tier3_matrix_ops.csv'),'w');
mn=[1,1;2,3;3,2;4,4;5,2;1,6;6,1;7,5];
for k=1:size(mn,1)
    emit(fid,sprintf('K_%d_%d',mn(k,1),mn(k,2)),'K',commutationMatrix(mn(k,1),mn(k,2)));
end
for n=1:8
    emit(fid,sprintf('D_%d',n),'D',duplicationMatrix(n));
    emit(fid,sprintf('L_%d',n),'L',eliminationMatrix(n));
end
fclose(fid);
%% BellNumber, CatalanNumber, subfactorial
% BellNumber uses a literal table for n<=219 and a recurrence above.
fid=fopen(fullfile(OUTPUT_DIR,'tier3_combinatorics.csv'),'w');
bellN=[0:40,60,100,150,200,219,220,221,250];
emit(fid,'bell','n',bellN);
emit(fid,'bell','val',arrayfun(@BellNumber,bellN));
catN=[0:40,60,100,150];
emit(fid,'catalan','n',catN);
emit(fid,'catalan','val',arrayfun(@(n)CatalanNumber(n),catN));
subN=[0:40,50,100,150,170];
emit(fid,'subfactorial','n',subN);
emit(fid,'subfactorial','val',arrayfun(@subfactorial,subN));
fclose(fid);

%% getNextPermutation
fid=fopen(fullfile(OUTPUT_DIR,'tier3_permutations.csv'),'w');
for N=1:6
    [p,params]=getNextPermutation(N);
    seq=p.';
    while true
        [p,params]=getNextPermutation(p,params);
        if(isempty(p))
            break;
        end
        seq=[seq;p.'];%#ok<AGROW>
    end
    emit(fid,sprintf('N%d',N),'seq',seq);
end
fclose(fid);

%% triangleArea
tri_cases={
    [0;0],[1;0],[0;1];
    [0;0],[0;1],[1;1];
    [0.3;-1.2],[4.5;2.2],[-2.1;3.7];
    [-7;5],[2;-3.5],[6.25;8];
    [0;0],[1;1],[2;2];
    [1e8;1e8],[1e8+1;1e8],[1e8;1e8+1];
    [1e8+0.5;1e8+0.25],[1e8+1.75;1e8+0.5],[1e8+0.75;1e8+2.25];
    [1e-8;2e-8],[3e-8;1e-8],[2e-8;5e-8];
    [1e6+1/3;-1e6+0.1],[1e6+2/3;-1e6+0.3],[1e6+1/7;-1e6+0.7];
    [1;2],[1;2],[3;4]};
fid=fopen(fullfile(OUTPUT_DIR,'tier3_triangle_area.csv'),'w');
for k=1:size(tri_cases,1)
    name=sprintf('tri%d',k-1);
    emit(fid,name,'v1',tri_cases{k,1});
    emit(fid,name,'v2',tri_cases{k,2});
    emit(fid,name,'v3',tri_cases{k,3});
    emit(fid,name,'A',triangleArea(tri_cases{k,:}));
    emit(fid,name,'Apos',triangleArea(tri_cases{k,:},true));
end
fclose(fid);

%% NMEAChecksum
printable=char([32,34,35,37:41,43:126]);
nmea_cases={
    '!AIVDM,1,1,,B,15M67FC000G?ufbE`FepT@3n00Sa,0*5C';
    '$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47';
    '$GPGLL,4916.45,N,12311.12,W,225444,A,*1D';
    '$*00';
    ['!AIVDM,1,1,,A,13u?etPv2;0n:dDPwUM1U1Cb069D,0*24',char(13),char(10)];
    ['$',printable,'*00'];
    '$GPGGA,123519*ab';
    '!AIVDM,1,1,,A,x,0*';
    '$GPGGA,1';
    'GPGGA,1*00';
    '$*';
    ['\c:1234*00\!AIVDM,1,1,,B,15M67FC000G?ufbE`FepT@3n00Sa,0*5C'];
    '$GPGGA,a!b$c,1*00'};
fid=fopen(fullfile(OUTPUT_DIR,'tier3_nmea.csv'),'w');
for k=1:numel(nmea_cases)
    name=sprintf('nmea%d',k-1);
    emit(fid,name,'sentence',double(nmea_cases{k}));
    cs=NMEAChecksum(nmea_cases{k});
    if(isempty(cs))
        emit(fid,name,'checksum',zeros(0,0));
    else
        emit(fid,name,'checksum',double(cs));
    end
end
fclose(fid);

%% calcNEES, calcRMSE
rng(5);
xDim=3;
fid=fopen(fullfile(OUTPUT_DIR,'tier3_nees_rmse.csv'),'w');
L=[1.2,0,0;0.3,0.8,0;-0.2,0.4,2.1];
P0=L*L.';
% 2-D inputs: S samples, xTrue a column, PEst a matrix
S=6;
xTrue=[1;-2;0.5];
xEst=xTrue+L*randn(xDim,S);
emit(fid,'col','xTrue',xTrue);
emit(fid,'col','xEst',xEst);
emit(fid,'col','PEst',P0);
emit(fid,'col','nees',calcNEES(xTrue,xEst,P0));
emit(fid,'col','rmse',calcRMSE(xTrue,xEst));
% 2-D inputs: xTrue per sample, PEst per sample (3-D)
xTrueS=randn(xDim,S);
xEstS=xTrueS+L*randn(xDim,S);
PS=zeros(xDim,xDim,S);
for s=1:S
    Ls=L*(0.5+s/S);
    PS(:,:,s)=Ls*Ls.';
end
emit(fid,'per','xTrue',xTrueS);
emit(fid,'per','xEst',xEstS);
emit(fid,'per','PEst',reshape(PS,xDim,[]));
emit(fid,'per','nees',calcNEES(xTrueS,xEstS,PS));
emit(fid,'per','rmse',calcRMSE(xTrueS,xEstS));
% 3-D inputs: N runs, S samples; xTrue (xDim x N), PEst (xDim x xDim x N)
N=2;
S=4;
xTrueN=randn(xDim,N);
xEstN=repmat(xTrueN,[1,1,S])+reshape(L*randn(xDim,N*S),[xDim,N,S]);
PN=zeros(xDim,xDim,N);
for k=1:N
    Lk=L*(0.6+0.7*k);
    PN(:,:,k)=Lk*Lk.';
end
emit(fid,'runs','xTrue',xTrueN);
emit(fid,'runs','xEst',reshape(xEstN,xDim,[]));
emit(fid,'runs','PEst',reshape(PN,xDim,[]));
emit(fid,'runs','nees',calcNEES(xTrueN,xEstN,PN));
emit(fid,'runs','rmse',calcRMSE(xTrueN,xEstN));
% singular covariance: calcNEES uses pinv
Psing=[1,1,0;1,1,0;0,0,2];
xTrueC=[0;0;0];
xEstC=[0.3,-0.1;0.1,0.2;0.5,-0.4];
emit(fid,'singular','xTrue',xTrueC);
emit(fid,'singular','xEst',xEstC);
emit(fid,'singular','PEst',Psing);
emit(fid,'singular','nees',calcNEES(xTrueC,xEstC,Psing));
fclose(fid);

disp('capture_tier3 done');

function emit(fid,name,key,M)
    fprintf(fid,'%s,%s,%d,%d',name,key,size(M,1),size(M,2));
    M=M.';
    for v=M(:).'
        fprintf(fid,',%.17g',v);
    end
    fprintf(fid,'\n');
end

function M=clusterToMat(C,maxDeg)
    M=zeros(maxDeg+1,maxDeg+1);
    for n=0:maxDeg
        for m=0:n
            M(n+1,m+1)=C(n+1,m+1);
        end
    end
end
