%CAPTURE_ASSIGNMENT Capture MATLAB TCL reference values for the 2D, 3D and
%k-best assignment functions, matched by pytcl.assignment_algorithms
%assign2d / hungarian / assign3d / murty. Inputs are captured next to the
%outputs (seeded rng, see below), so the test reads them from the fixtures.
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. No MEX is built:
%assign2D, assign2DHungarian, assign3D and kBest2DAssign (through
%MurtyData/assign2DByCol) all run their .m implementations. rng seed
%20261217 ('twister').
%
%Format (one file per function): one line per quantity,
%  case,key,nRow,nCol,v1,v2,...   values row-major, %.17g, Inf/-Inf/NaN as text.
%Keys: C (input), maximize, k, and the function outputs. An empty output
%(infeasible problem) has nRow=0.
%
%assignment_2d.csv, assignment_hungarian.csv: C, maximize, col4row, row4col, gain
%assignment_kbest.csv: C, maximize, k, col4row (numRow x nSol), row4col, gain (nSol x 1)
%assignment_3d.csv: C (n1 x n2*n3, row-major over the (j,k) pairs), dims, maximize,
%  tuples (3 x n1), fStar, qStar, exitCode

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

rng(20261217,'twister');

docExample=[Inf,  2,   Inf,Inf,3;
              7,  Inf, 23, Inf,Inf;
             17,  24,  Inf,Inf,Inf;
            Inf,  6,   13, 20, Inf];
murty10=[7,51,52,87,38,60,74,66,0,20;
        50,12,0,64,8,53,0,46,76,42;
        27,77,0,18,22,48,44,13,0,57;
        62,0,3,8,5,6,14,0,26,39;
        0,97,0,5,13,0,41,31,62,48;
        79,68,0,0,15,12,17,47,35,43;
        76,99,48,27,34,0,0,0,28,0;
        0,20,9,27,46,15,84,19,3,24;
        56,10,45,39,0,93,67,79,19,38;
        27,0,39,53,46,24,69,46,23,1];
infeasible=[1,Inf,Inf;2,Inf,Inf;3,4,5];
tie3=[2,1,1;1,2,1;1,1,2];
negMixed=randn(6,6)*50;
sq5=round(1000*rand(5,5))/10;
rect46=round(1000*rand(4,6))/10;
rect64=round(1000*rand(6,4))/10;
allNeg=-round(1000*rand(5,5))/10-1;
big=round(10000*rand(12,12))/100;
oneRow=[5,2,9,4];
oneCol=[5;2;9;4];
single=7;

cases2d={ ...
    'sq5',sq5,false; 'sq5',sq5,true; ...
    'rect4x6',rect46,false; 'rect4x6',rect46,true; ...
    'rect6x4',rect64,false; 'rect6x4',rect64,true; ...
    'docInf',docExample,false; 'docInfNeg',-docExample,true; ...
    'infeasible',infeasible,false; 'infeasibleMax',-infeasible,true; ...
    'tie3',tie3,false; 'tie3',tie3,true; ...
    'murty10',murty10,false; 'murty10',murty10,true; ...
    'negMixed',negMixed,false; 'negMixed',negMixed,true; ...
    'allNeg',allNeg,false; 'allNeg',allNeg,true; ...
    'big12',big,false; 'big12',big,true; ...
    'oneRow',oneRow,false; 'oneRow',oneRow,true; ...
    'oneCol',oneCol,false; 'oneCol',oneCol,true; ...
    'single',single,false};

fid1=fopen(fullfile(OUTPUT_DIR,'assignment_2d.csv'),'w');
fid2=fopen(fullfile(OUTPUT_DIR,'assignment_hungarian.csv'),'w');
for idx=1:size(cases2d,1)
    name=sprintf('%s_%s',cases2d{idx,1},ternary(cases2d{idx,3},'max','min'));
    C=cases2d{idx,2};
    mx=cases2d{idx,3};
    [c4r,r4c,g]=assign2D(C,mx);
    emit(fid1,name,'C',C);
    emit(fid1,name,'maximize',double(mx));
    emit(fid1,name,'col4row',c4r(:));
    emit(fid1,name,'row4col',r4c(:));
    emit(fid1,name,'gain',g);
    try
        [c4r,r4c,g]=assign2DHungarian(C,mx);
    catch ME
        fprintf('Hungarian %s failed: %s\n',name,ME.message);
        continue;
    end
    emit(fid2,name,'C',C);
    emit(fid2,name,'maximize',double(mx));
    emit(fid2,name,'col4row',c4r(:));
    emit(fid2,name,'row4col',r4c(:));
    emit(fid2,name,'gain',g);
end
fclose(fid1);
fclose(fid2);

kcases={ ...
    'murty10',murty10,false,1; 'murty10',murty10,false,3; 'murty10',murty10,false,10; ...
    'murty10',murty10,true,3; ...
    'sq5',sq5,false,1; 'sq5',sq5,false,3; 'sq5',sq5,false,20; 'sq5',sq5,true,5; ...
    'rect4x6',rect46,false,3; 'rect4x6',rect46,true,3; ...
    'rect6x4',rect64,false,3; 'rect6x4',rect64,true,3; ...
    'small3',[4,1,3;2,0,5;3,2,2],false,10; ...
    'small2x3',[4,1,3;2,0,5],false,10; ...
    'small3',[4,1,3;2,0,5;3,2,2],true,10; ...
    'docInf',docExample,false,3; 'docInf',docExample,false,100; ...
    'tie3',tie3,false,6; 'infeasible',infeasible,false,3};
fid=fopen(fullfile(OUTPUT_DIR,'assignment_kbest.csv'),'w');
for idx=1:size(kcases,1)
    C=kcases{idx,2};
    mx=kcases{idx,3};
    k=kcases{idx,4};
    name=sprintf('%s_%s_k%d',kcases{idx,1},ternary(mx,'max','min'),k);
    try
        [c4r,r4c,g]=kBest2DAssign(C,k,mx);
    catch ME
        fprintf('kBest %s failed: %s\n',name,ME.message);
        continue;
    end
    emit(fid,name,'C',C);
    emit(fid,name,'maximize',double(mx));
    emit(fid,name,'k',k);
    emit(fid,name,'col4row',c4r);
    emit(fid,name,'row4col',r4c);
    emit(fid,name,'gain',g(:));
end
fclose(fid);

C3={ ...
    'rand345',round(1000*rand(3,4,5))/10,false; ...
    'rand345',round(1000*rand(3,4,5))/10,true; ...
    'rand444',round(1000*rand(4,4,4))/10,false; ...
    'rand555',round(1000*rand(5,5,5))/10,false; ...
    'rand555',round(1000*rand(5,5,5))/10,true; ...
    'rand6810',round(1000*rand(6,8,10))/10,false; ...
    'rand6810',round(1000*rand(6,8,10))/10,true};
%A tensor with a planted unique optimum: the tuples (i,p2(i),p3(i)) cost 1
%and everything else costs 10 to 20.
planted=10+10*rand(5,6,7);
p2=[3,1,5,2,6];
p3=[7,2,4,1,5];
for i=1:5
    planted(i,p2(i),p3(i))=1;
end
C3(end+1,:)={'planted567',planted,false};
fid=fopen(fullfile(OUTPUT_DIR,'assignment_3d.csv'),'w');
for idx=1:size(C3,1)
    C=C3{idx,2};
    mx=C3{idx,3};
    name=sprintf('%s_%s',C3{idx,1},ternary(mx,'max','min'));
    [tuples,fStar,qStar,~,exitCode]=assign3D(C,mx);
    n=size(C);
    emit(fid,name,'dims',n(:)');
    emit(fid,name,'C',reshape(permute(C,[1,3,2]),n(1),[]));
    emit(fid,name,'maximize',double(mx));
    emit(fid,name,'tuples',tuples);
    emit(fid,name,'fStar',fStar);
    emit(fid,name,'qStar',qStar);
    emit(fid,name,'exitCode',exitCode);
end
fclose(fid);
disp('capture_assignment done');

function out=ternary(cond,a,b)
    if(cond)
        out=a;
    else
        out=b;
    end
end

function emit(fid,name,key,M)
    fprintf(fid,'%s,%s,%d,%d',name,key,size(M,1),size(M,2));
    M=M.';
    for v=M(:).'
        if(isnan(v))
            fprintf(fid,',NaN');
        elseif(isinf(v))
            fprintf(fid,',%s',ternary(v>0,'Inf','-Inf'));
        else
            fprintf(fid,',%.17g',v);
        end
    end
    fprintf(fid,'\n');
end
