%CAPTURE_QMC_SAMPLERS Capture MATLAB TCL reference values for the sampling
%members of the QMC Kalman family, matched by:
%  discQMCKalPred    qmc_kf_predict
%  QMCKalUpdate      qmc_kf_update
%  QMCKalMeasPred    qmc_kf_meas_pred
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. No MEX is built.
%
%Each function makes exactly one randn(xDim,numSamples) call per component
%and multiplies it by cholSemiDef(P,'lower') (discQMCKalPred, method 0) or
%cholSemiDef(P,'lower',1) (QMCKalUpdate, QMCKalMeasPred). For each case this
%script draws U=randn(xDim,N) after rng(seed), then re-seeds and runs the
%function, so the saved U is the draw the function consumed. It asserts that
%the function consumed exactly numComp draws of that size (the next randn
%after the call equals the next randn after the bare draws) and that a second
%run from the same seed is bitwise identical. The tests pass U to pytcl as
%normal_draws.
%
%Inputs are written next to the outputs; only the f/h handles and the
%stateTrans/stateDiffTrans/stateAvgFun/innovTrans/measAvgFun hooks are
%mirrored in tests/validation/test_qmc_kalman.py.
%
%Format (one file per function): one line per quantity,
%  case,key,nRow,nCol,v1,v2,...   values row-major, %.17g.
%A hypermatrix T is written as one key per slice, T_1,T_2,...
%
%qmc_samplers_predict.csv:   xPrev,PPrev,Q,N,U -> xPred,PPred
%qmc_samplers_update.csv:    xPred,PPred,z,R,N,U -> xUpdate,PUpdate,innov,Pzz,W
%qmc_samplers_meas_pred.csv: xPred,PPred,zDim,N,U_k (one per component) ->
%                            zPred,PzPred_k,Pxz_k
%qmc_samplers_factors.csv:   every covariance above (case predict_*, update_*,
%                            meas_pred_<case>_<k>, pivot) with S0=cholSemiDef(P,'lower')
%                            and S1=cholSemiDef(P,'lower',1)
%qmc_samplers_pivot.csv:     update_pivot / meas_pred_pivot (2x2) and
%                            update_pivot3 / meas_pred_pivot3 (3x3), a P for which ldl
%                            pivots; S is cholSemiDef(P,'lower',1)

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

wrapAng=@(a)mod(a+pi,2*pi)-pi;
circMean=@(X,w)[atan2(sin(X(1,:))*w(:),cos(X(1,:))*w(:));X(2:end,:)*w(:)];
wrapRow1=@(X)[wrapAng(X(1,:));X(2:end,:)];
bearingAvg=@(Z,w)[Z(1,:)*w(:);atan2(sin(Z(2,:))*w(:),cos(Z(2,:))*w(:))];
bearingInnov=@(a,b)[a(1,:)-b(1,:);wrapAng(a(2,:)-b(2,:))];

fN4=@(x)[x(1)+0.5*x(2)*cos(x(3));0.98*x(2);x(3)+0.1*x(4);x(4)];
fWrap=@(x)[x(1)+0.5*x(2)+0.1*sin(x(1));0.95*x(2)];
hRB=@(x)[sqrt(x(1)^2+x(3)^2);atan2(x(3),x(1))];
hWrap=@(x)[sin(x(1));x(2)];
F2=[1,0.5;0,1];
F3=[1,0.5,0.125;0,1,0.5;0,0,1];
Pdef3=[1,0;0,1;1,1]*[1,0;0,1;1,1]'*0.4;

facs={};
%% discQMCKalPred
fid=fopen(fullfile(OUTPUT_DIR,'qmc_samplers_predict.csv'),'w');
cases={ ...
    'lin2',      1001, [1;-0.5], [0.6,0.1;0.1,0.3], @(x)F2*x, 0.01*eye(2), 64, [], [], []; ...
    'nonlin4',   1002, [2;1;0.3;0.2], diag([0.5,0.2,0.1,0.05]), fN4, 0.02*eye(4), 100, [], [], []; ...
    'wrap2',     1003, [3.0;0.4], [0.3,0.05;0.05,0.1], fWrap, 0.01*eye(2), 80, wrapRow1, circMean, wrapRow1; ...
    'semidef3',  1004, [1;-0.5;0.25], Pdef3, @(x)F3*x, 0.01*eye(3), 50, [], [], []; ...
    'default100',1005, [0.5;-1], [0.4,-0.1;-0.1,0.5], @(x)F2*x, 0.05*eye(2), [], [], [], []};
for idx=1:size(cases,1)
    [nm,seed,xPrev,PPrev,f,Q,N,sdt,saf,st]=deal(cases{idx,:});
    xDim=size(xPrev,1);
    nDraw=N;
    if(isempty(nDraw))
        nDraw=100;
    end
    rng(seed,'twister');U=randn(xDim,nDraw);nextExpected=randn(1);
    rng(seed,'twister');
    [xPred,PPred]=discQMCKalPred(xPrev,PPrev,f,Q,N,sdt,saf,st);
    nextActual=randn(1);
    if(nextActual~=nextExpected)
        error('%s: discQMCKalPred did not consume exactly one randn(xDim,N).',nm);
    end
    rng(seed,'twister');
    [xPred2,PPred2]=discQMCKalPred(xPrev,PPrev,f,Q,N,sdt,saf,st);
    if(~isequal(xPred,xPred2)||~isequal(PPred,PPred2))
        error('%s: discQMCKalPred is not reproducible from the seed.',nm);
    end
    facs(end+1,:)={['predict_' nm],PPrev};
    emit(fid,nm,'xPrev',xPrev);emit(fid,nm,'PPrev',PPrev);emit(fid,nm,'Q',Q);
    emit(fid,nm,'N',nDraw);emit(fid,nm,'U',U);
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'PPred',PPred);
end
fclose(fid);

%% QMCKalUpdate
fid=fopen(fullfile(OUTPUT_DIR,'qmc_samplers_update.csv'),'w');
cases={ ...
    'lin2',      2001, [1;0.5], [1,0.2;0.2,0.8], 1.4, 0.5, @(x)[1,0]*x, 64, [], [], [], []; ...
    'rb4',       2002, [30;1;40;-0.5], diag([4,0.5,5,0.5]), [49;0.93], diag([0.5,1e-3]), hRB, 100, [], [], [], []; ...
    'rbwrap',    2003, [-30;1;5;-0.5], diag([4,0.5,0.5,0.5]), [30.5;3.0], diag([0.5,1e-3]), hRB, 120, bearingInnov, bearingAvg, [], []; ...
    'wrap2',     2004, [3.0;0.4], [0.3,0.05;0.05,0.1], [0.2;0.5], 0.02*eye(2), hWrap, 90, [], [], wrapRow1, wrapRow1; ...
    'semidef3',  2005, [1;-0.5;0.25], Pdef3, [1.2;-0.4], 0.04*eye(2), @(x)[x(1);x(2)], 50, [], [], [], []; ...
    'default100',2006, [0.5;-1], [0.4,-0.1;-0.1,0.5], 0.3, 0.2, @(x)x(1)+x(2)^2, [], [], [], [], []};
for idx=1:size(cases,1)
    [nm,seed,xPred,PPred,z,R,h,N,it,maf,sdt,st]=deal(cases{idx,:});
    xDim=size(xPred,1);
    nDraw=N;
    if(isempty(nDraw))
        nDraw=100;
    end
    rng(seed,'twister');U=randn(xDim,nDraw);nextExpected=randn(1);
    rng(seed,'twister');
    [xUpdate,PUpdate,innov,Pzz,W]=QMCKalUpdate(xPred,PPred,z,R,h,N,it,maf,sdt,st);
    nextActual=randn(1);
    if(nextActual~=nextExpected)
        error('%s: QMCKalUpdate did not consume exactly one randn(xDim,N).',nm);
    end
    rng(seed,'twister');
    [xUpdate2,PUpdate2]=QMCKalUpdate(xPred,PPred,z,R,h,N,it,maf,sdt,st);
    if(~isequal(xUpdate,xUpdate2)||~isequal(PUpdate,PUpdate2))
        error('%s: QMCKalUpdate is not reproducible from the seed.',nm);
    end
    facs(end+1,:)={['update_' nm],PPred};
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'PPred',PPred);emit(fid,nm,'z',z);
    emit(fid,nm,'R',R);emit(fid,nm,'N',nDraw);emit(fid,nm,'U',U);
    emit(fid,nm,'xUpdate',xUpdate);emit(fid,nm,'PUpdate',PUpdate);
    emit(fid,nm,'innov',innov);emit(fid,nm,'Pzz',Pzz);emit(fid,nm,'W',W);
end
fclose(fid);

%% QMCKalMeasPred
fid=fopen(fullfile(OUTPUT_DIR,'qmc_samplers_meas_pred.csv'),'w');
xB=[2,-1;1,0.5;0.3,0.2;0.2,-0.1];
PB=cat(3,diag([0.5,0.2,0.1,0.05]),diag([0.3,0.4,0.2,0.1]));
xR=[30,-25;1,-1;40,35;-0.5,0.5];
PR=cat(3,diag([4,0.5,5,0.5]),diag([3,0.4,4,0.3]));
cases={ ...
    'lin2',      3001, [1;0.5], [1,0.2;0.2,0.8], 1, @(x)[1,0]*x, 64, [], [], [], []; ...
    'rb4',       3002, xR(:,1), PR(:,:,1), 2, hRB, 100, [], [], [], []; ...
    'rbwrap',    3003, [-30;1;5;-0.5], diag([4,0.5,0.5,0.5]), 2, hRB, 120, bearingInnov, bearingAvg, [], []; ...
    'wrap2',     3004, [3.0;0.4], [0.3,0.05;0.05,0.1], 2, hWrap, 90, [], [], wrapRow1, wrapRow1; ...
    'semidef3',  3005, [1;-0.5;0.25], Pdef3, 2, @(x)[x(1);x(2)], 50, [], [], [], []; ...
    'bank2',     3006, xR, PR, 2, hRB, 80, [], [], [], []; ...
    'default100',3007, [0.5;-1], [0.4,-0.1;-0.1,0.5], 1, @(x)x(1)+x(2)^2, [], [], [], [], []};
for idx=1:size(cases,1)
    [nm,seed,xPred,PPred,zDim,h,N,it,maf,sdt,st]=deal(cases{idx,:});
    xDim=size(xPred,1);
    numComp=size(xPred,2);
    nDraw=N;
    if(isempty(nDraw))
        nDraw=100;
    end
    rng(seed,'twister');
    Us=cell(1,numComp);
    for k=1:numComp
        Us{k}=randn(xDim,nDraw);
    end
    nextExpected=randn(1);
    rng(seed,'twister');
    [zPred,PzPred,otherInfo]=QMCKalMeasPred(xPred,PPred,zDim,h,N,it,maf,sdt,st);
    nextActual=randn(1);
    if(nextActual~=nextExpected)
        error('%s: QMCKalMeasPred did not consume one randn(xDim,N) per component.',nm);
    end
    rng(seed,'twister');
    [zPred2,PzPred2]=QMCKalMeasPred(xPred,PPred,zDim,h,N,it,maf,sdt,st);
    if(~isequal(zPred,zPred2)||~isequal(PzPred,PzPred2))
        error('%s: QMCKalMeasPred is not reproducible from the seed.',nm);
    end
    for k=1:numComp
        facs(end+1,:)={sprintf('meas_pred_%s_%d',nm,k),PPred(:,:,k)};
    end
    emit(fid,nm,'xPred',xPred);emit3(fid,nm,'PPred',PPred);emit(fid,nm,'zDim',zDim);
    emit(fid,nm,'N',nDraw);
    for k=1:numComp
        emit(fid,nm,sprintf('U_%d',k),Us{k});
    end
    emit(fid,nm,'zPred',zPred);emit3(fid,nm,'PzPred',PzPred);
    emit3(fid,nm,'Pxz',otherInfo.Pxz);
end
fclose(fid);
%% Pivoting ldl (QMCKalUpdate, QMCKalMeasPred)
%With a small diagonal entry beside large off-diagonals, the two-output ldl in
%cholSemiDef(P,'lower',1) pivots, so its factor S is permuted rather than
%triangular and is not chol(P). S is saved so the tests can pin the factor.
fid=fopen(fullfile(OUTPUT_DIR,'qmc_samplers_pivot.csv'),'w');
Ppiv=[0.1,0.2;0.2,1.0];
xPiv=[0.3;0.5];
hPiv=@(x)x(1)+x(2)^2;
N=40;
S=cholSemiDef(Ppiv,'lower',1);
if(isequal(S,tril(S)))
    error('The pivot case did not pivot.');
end
nm='update_pivot';seed=4001;
rng(seed,'twister');U=randn(2,N);nextExpected=randn(1);
rng(seed,'twister');
[xUpdate,PUpdate,innov,Pzz,W]=QMCKalUpdate(xPiv,Ppiv,0.9,0.2,hPiv,N);
if(randn(1)~=nextExpected)
    error('%s: QMCKalUpdate did not consume exactly one randn(xDim,N).',nm);
end
emit(fid,nm,'xPred',xPiv);emit(fid,nm,'PPred',Ppiv);emit(fid,nm,'z',0.9);
emit(fid,nm,'R',0.2);emit(fid,nm,'N',N);emit(fid,nm,'U',U);emit(fid,nm,'S',S);
emit(fid,nm,'xUpdate',xUpdate);emit(fid,nm,'PUpdate',PUpdate);
emit(fid,nm,'innov',innov);emit(fid,nm,'Pzz',Pzz);emit(fid,nm,'W',W);
nm='meas_pred_pivot';seed=4002;
rng(seed,'twister');U=randn(2,N);nextExpected=randn(1);
rng(seed,'twister');
[zPred,PzPred,otherInfo]=QMCKalMeasPred(xPiv,Ppiv,1,hPiv,N);
if(randn(1)~=nextExpected)
    error('%s: QMCKalMeasPred did not consume exactly one randn(xDim,N).',nm);
end
emit(fid,nm,'xPred',xPiv);emit(fid,nm,'PPred',Ppiv);emit(fid,nm,'zDim',1);
emit(fid,nm,'N',N);emit(fid,nm,'U',U);emit(fid,nm,'S',S);
emit(fid,nm,'zPred',zPred);emit(fid,nm,'PzPred',PzPred);emit(fid,nm,'Pxz',otherInfo.Pxz);
%Three-state pivoting covariance, also non-triangular under ldl.
Bpiv=[0.2,0,0;1.0,0.1,0;0.3,0.5,0.2];
Ppiv3=Bpiv*Bpiv';
xPiv3=[0.3;0.5;0.2];
hPiv3=@(x)x(1)+x(2)*x(3);
S3=cholSemiDef(Ppiv3,'lower',1);
if(isequal(S3,tril(S3)))
    error('The 3x3 pivot case did not pivot.');
end
nm='update_pivot3';seed=4003;
rng(seed,'twister');U=randn(3,N);nextExpected=randn(1);
rng(seed,'twister');
[xUpdate,PUpdate,innov,Pzz,W]=QMCKalUpdate(xPiv3,Ppiv3,0.9,0.2,hPiv3,N);
if(randn(1)~=nextExpected)
    error('%s: QMCKalUpdate did not consume exactly one randn(xDim,N).',nm);
end
emit(fid,nm,'xPred',xPiv3);emit(fid,nm,'PPred',Ppiv3);emit(fid,nm,'z',0.9);
emit(fid,nm,'R',0.2);emit(fid,nm,'N',N);emit(fid,nm,'U',U);emit(fid,nm,'S',S3);
emit(fid,nm,'xUpdate',xUpdate);emit(fid,nm,'PUpdate',PUpdate);
emit(fid,nm,'innov',innov);emit(fid,nm,'Pzz',Pzz);emit(fid,nm,'W',W);
nm='meas_pred_pivot3';seed=4004;
rng(seed,'twister');U=randn(3,N);nextExpected=randn(1);
rng(seed,'twister');
[zPred,PzPred,otherInfo]=QMCKalMeasPred(xPiv3,Ppiv3,1,hPiv3,N);
if(randn(1)~=nextExpected)
    error('%s: QMCKalMeasPred did not consume exactly one randn(xDim,N).',nm);
end
emit(fid,nm,'xPred',xPiv3);emit(fid,nm,'PPred',Ppiv3);emit(fid,nm,'zDim',1);
emit(fid,nm,'N',N);emit(fid,nm,'U',U);emit(fid,nm,'S',S3);
emit(fid,nm,'zPred',zPred);emit(fid,nm,'PzPred',PzPred);emit(fid,nm,'Pxz',otherInfo.Pxz);
fclose(fid);
facs(end+1,:)={'pivot',Ppiv};
facs(end+1,:)={'pivot3',Ppiv3};
fid=fopen(fullfile(OUTPUT_DIR,'qmc_samplers_factors.csv'),'w');
for idx=1:size(facs,1)
    emit(fid,facs{idx,1},'P',facs{idx,2});
    emit(fid,facs{idx,1},'S0',cholSemiDef(facs{idx,2},'lower'));
    emit(fid,facs{idx,1},'S1',cholSemiDef(facs{idx,2},'lower',1));
end
fclose(fid);
disp('capture_qmc_samplers done');

function emit3(fid,name,key,M)
    for k=1:size(M,3)
        emit(fid,name,sprintf('%s_%d',key,k),M(:,:,k));
    end
end

function emit(fid,name,key,M)
    if(isempty(M))
        fprintf(fid,'%s,%s,0,0\n',name,key);
        return;
    end
    fprintf(fid,'%s,%s,%d,%d',name,key,size(M,1),size(M,2));
    M=M.';
    for v=M(:).'
        fprintf(fid,',%.17g',v);
    end
    fprintf(fid,'\n');
end
