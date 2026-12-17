%CAPTURE_FILTERS Capture MATLAB TCL reference values for the Kalman-family
%filters and the two ported smoother pieces, matched by:
%  KalmanUpdate/discKalPred             kf_update / kf_predict
%  EKFUpdate/discEKFPred                ekf_update / ekf_predict
%  sqrtKalmanUpdate/sqrtDiscKalPred     srkf_update / srkf_predict
%  infoFilterUpdate/infoFilterDiscPred  information_filter_update / _predict
%  HInfinityUpdate                      hinf_update
%  cubKalUpdate/discCubKalPred          ckf_update / ckf_predict
%  KalmanFIRSmootherCoeffs              kalman_fir_smoother_coeffs
%  sqrtInfoBatchSmoother                sqrt_info_batch_smoother
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. No MEX is built; every
%function runs its .m implementation. rng seed 20261218 ('twister'). Inputs are
%written next to the outputs, so the tests read them from the fixtures; only
%the h/f function handles are mirrored in the test module.
%
%sqrtInfoBatchSmoother is captured three ways. The shipped file reads Rw/Rwx
%one index below where its forward pass stores them (the first smoothed step
%consumes never-written zeros) and puts u into the data column of the
%smoothing QR, where the control cancels. Two shims are generated from the
%shipped text at capture time (nothing is committed): 'idx' fixes only the
%index, 'idxu' fixes the index and zeroes the control entry.
%
%Format (one file per function): one line per quantity,
%  case,key,nRow,nCol,v1,v2,...   values row-major, %.17g, Inf/-Inf/NaN as text.
%A hypermatrix T is written as one key per slice, T_1,T_2,... An empty matrix
%has nRow=0.
%
%filters_kf_update.csv:      xPred,PPred,z,R,H -> xUpdate,PUpdate,innov,Pzz,W
%filters_kf_predict.csv:     xPrev,PPrev,F,Q,u (u empty = omitted) -> xPred,PPred
%filters_ekf_update.csv:     xPred,PPred,z,R -> xUpdate,PUpdate,innov,Pzz,W
%                            (h and its Jacobian are mirrored in the test)
%filters_ekf_predict.csv:    xPrev,PPrev,Q -> xPred,PPred
%filters_sqrt_update.csv:    xPred,SPred,z,SR,H -> xUpdate,SUpdate,innov,Szz,W
%filters_sqrt_predict.csv:   xPrev,SPrev,F,SQ,u -> xPred,SPred
%filters_info_update.csv:    yPred,PInvPred,z,R,H -> yUpdate,PInvUpdate
%filters_info_predict.csv:   yPrev,PInvPrev,F,Q,u -> yPred,PInvPred
%filters_hinf.csv:           xPred,PPred,z,RInv,H,gammaVal,QBar -> xUpdate,PUpdate,innov,W
%filters_cub_update.csv:     xPred,PPred,z,R,xi,w -> xUpdate,PUpdate,innov,Pzz,W
%                            ('fifth' cases omit xi,w so MATLAB's default is used;
%                            the captured xi,w are the points it picked)
%filters_cub_predict.csv:    xPrev,PPrev,Q,xi,w -> xPred,PPred
%filters_fir_coeffs.csv:     H_k,F_k,R_k,Q_k,kD -> A_k,B_k,PkN
%filters_sqrt_info_smoother.csv: ySqrtPred,PInvSqrtPred,z,u,H_k,F_k,SR_k,SQ_k,
%                            Gamma_k,kD -> ySqrtEst,PInvSqrtEst_k for the
%                            variants shipped_, idx_ and idxu_

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

rng(20261218,'twister');

T=0.5;

%% KalmanUpdate
fid=fopen(fullfile(OUTPUT_DIR,'filters_kf_update.csv'),'w');
cases={ ...
    'cv2', [1;1], [0.35,0.5;0.5,1.1], 1.2, 0.1, [1,0]; ...
    'illcond2', [3;-1], [1e4,0;0,1e-4], 2.5, 0.2, [1,1]; ...
    'full3', [1;2;-1], randPD(3), [0.7;2.2], randPD(2), randn(2,3); ...
    'four2', [10;1;-5;0.5], randPD(4), [10.4;-4.6], randPD(2), [1,0,0,0;0,0,1,0]};
for idx=1:size(cases,1)
    [xPred,PPred,z,R,H]=deal(cases{idx,2:6});
    [xUpdate,PUpdate,innov,Pzz,W]=KalmanUpdate(xPred,PPred,z,R,H);
    nm=cases{idx,1};
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'PPred',PPred);emit(fid,nm,'z',z);
    emit(fid,nm,'R',R);emit(fid,nm,'H',H);
    emit(fid,nm,'xUpdate',xUpdate);emit(fid,nm,'PUpdate',PUpdate);
    emit(fid,nm,'innov',innov);emit(fid,nm,'Pzz',Pzz);emit(fid,nm,'W',W);
end
fclose(fid);

%% discKalPred
fid=fopen(fullfile(OUTPUT_DIR,'filters_kf_predict.csv'),'w');
Fcv=[1,T;0,1];
Qcv=[T^3/3,T^2/2;T^2/2,T]*0.2;
F4=eye(4)+0.1*randn(4);
cases={ ...
    'cv2_nou', [0;1], [1,0.2;0.2,0.5], Fcv, Qcv, []; ...
    'cv2_u', [0;1], [1,0.2;0.2,0.5], Fcv, Qcv, [0.1;-0.05]; ...
    'rand4_u', randn(4,1), randPD(4), F4, randPD(4)/10, randn(4,1)};
for idx=1:size(cases,1)
    [xPrev,PPrev,F,Q,u]=deal(cases{idx,2:6});
    if(isempty(u))
        [xPred,PPred]=discKalPred(xPrev,PPrev,F,Q);
    else
        [xPred,PPred]=discKalPred(xPrev,PPrev,F,Q,u);
    end
    nm=cases{idx,1};
    emit(fid,nm,'xPrev',xPrev);emit(fid,nm,'PPrev',PPrev);emit(fid,nm,'F',F);
    emit(fid,nm,'Q',Q);emit(fid,nm,'u',u);
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'PPred',PPred);
end
fclose(fid);

%% EKFUpdate (numIter=0, explicit Jacobian)
fid=fopen(fullfile(OUTPUT_DIR,'filters_ekf_update.csv'),'w');
hRB=@(x)[sqrt(x(1)^2+x(3)^2);atan2(x(3),x(1))];
JRB=@(x)rangeBearingJacobian(x);
hQ=@(x)x(1)^2/20+x(2)*x(1)/10;
JQ=@(x)[x(1)/10+x(2)/10,x(1)/10];
cases={ ...
    'rangeBearingA', [100;5;50;-2], diag([25,4,25,4])+0.3, [105.2;0.45], diag([4,1e-4]), hRB, JRB; ...
    'rangeBearingB', [-30;1;80;3], randPD(4)*10, [86.0;1.9], [3,0.01;0.01,2e-4], hRB, JRB; ...
    'quadScalar', [4;2], [2,0.3;0.3,1], 1.9, 0.25, hQ, JQ};
for idx=1:size(cases,1)
    [xPred,PPred,z,R,h,HJ]=deal(cases{idx,2:5},cases{idx,6:7});
    [xUpdate,PUpdate,innov,Pzz,W]=EKFUpdate(xPred,PPred,z,R,h,HJ);
    nm=cases{idx,1};
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'PPred',PPred);emit(fid,nm,'z',z);
    emit(fid,nm,'R',R);
    emit(fid,nm,'xUpdate',xUpdate);emit(fid,nm,'PUpdate',PUpdate);
    emit(fid,nm,'innov',innov);emit(fid,nm,'Pzz',Pzz);emit(fid,nm,'W',W);
end
fclose(fid);

%% discEKFPred (explicit Jacobian, no Hessian)
fid=fopen(fullfile(OUTPUT_DIR,'filters_ekf_predict.csv'),'w');
f3=@(x)[x(1)+T*x(2);x(2)+0.1*sin(x(3));0.9*x(3)+0.05*x(1)*x(2)];
J3=@(x)[1,T,0;0,1,0.1*cos(x(3));0.05*x(2),0.05*x(1),0.9];
f2=@(x)[x(1)+T*x(2)*exp(-0.1*x(1));x(2)*cos(0.2)-0.05*x(1)^2];
J2=@(x)[1-T*0.1*x(2)*exp(-0.1*x(1)),T*exp(-0.1*x(1));-0.1*x(1),cos(0.2)];
cases={ ...
    'nl3', [1;2;0.5], randPD(3), randPD(3)/20, f3, J3; ...
    'nl2', [0.5;-1], [0.4,0.1;0.1,0.3], diag([0.01,0.02]), f2, J2};
for idx=1:size(cases,1)
    [xPrev,PPrev,Q,f,FJ]=deal(cases{idx,2:6});
    [xPred,PPred]=discEKFPred(xPrev,PPrev,f,FJ,Q);
    nm=cases{idx,1};
    emit(fid,nm,'xPrev',xPrev);emit(fid,nm,'PPrev',PPrev);emit(fid,nm,'Q',Q);
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'PPred',PPred);
end
fclose(fid);

%% sqrtKalmanUpdate (the last three are rank-deficient SPred)
fid=fopen(fullfile(OUTPUT_DIR,'filters_sqrt_update.csv'),'w');
P3=randPD(3);R2=randPD(2);P4=randPD(4);R2b=randPD(2);
H3=randn(2,3);
cases={ ...
    'cv2', [1;1], chol([0.35,0.5;0.5,1.1],'lower'), 1.2, chol(0.1,'lower'), [1,0]; ...
    'full3', [1;2;-1], chol(P3,'lower'), [0.7;2.2], chol(R2,'lower'), H3; ...
    'four2', [10;1;-5;0.5], chol(P4,'lower'), [10.4;-4.6], chol(R2b,'lower'), [1,0,0,0;0,0,1,0]; ...
    'rank1_2', [1;0.5], [1,0;0.5,0], 1.3, 0.3, [1,0]; ...
    'rank1_2_nullH', [1;0.5], [1,0;0.5,0], 1.3, 0.3, [0.5,-1]; ...
    'rank2_3', [1;2;-1], [1,0,0;0.5,0,0;0.2,0.1,0.3], [0.7;2.2], chol(R2,'lower'), H3};
for idx=1:size(cases,1)
    [xPred,SPred,z,SR,H]=deal(cases{idx,2:6});
    [xUpdate,SUpdate,innov,Szz,W]=sqrtKalmanUpdate(xPred,SPred,z,SR,H);
    nm=cases{idx,1};
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'SPred',SPred);emit(fid,nm,'z',z);
    emit(fid,nm,'SR',SR);emit(fid,nm,'H',H);
    emit(fid,nm,'xUpdate',xUpdate);emit(fid,nm,'SUpdate',SUpdate);
    emit(fid,nm,'innov',innov);emit(fid,nm,'Szz',Szz);emit(fid,nm,'W',W);
end
fclose(fid);

%% sqrtDiscKalPred (the last three are rank-deficient SPrev and/or SQ)
fid=fopen(fullfile(OUTPUT_DIR,'filters_sqrt_predict.csv'),'w');
F3=eye(3)+0.1*randn(3);
cases={ ...
    'cv2_nou', [0;1], chol([1,0.2;0.2,0.5],'lower'), Fcv, chol(Qcv,'lower'), []; ...
    'cv2_u', [0;1], chol([1,0.2;0.2,0.5],'lower'), Fcv, chol(Qcv,'lower'), [0.1;-0.05]; ...
    'rand3_u', randn(3,1), chol(randPD(3),'lower'), F3, chol(randPD(3)/10,'lower'), randn(3,1); ...
    'rank1_prev', [0;1], [1,0;0.5,0], Fcv, chol(Qcv,'lower'), []; ...
    'rank1_both', [0;1], [1,0;0.5,0], Fcv, [0.1,0;0.05,0], []; ...
    'rank2_prev3', randn(3,1), [1,0,0;0.5,0,0;0.2,0.1,0.3], F3, chol(randPD(3)/10,'lower'), []};
for idx=1:size(cases,1)
    [xPrev,SPrev,F,SQ,u]=deal(cases{idx,2:6});
    if(isempty(u))
        [xPred,SPred]=sqrtDiscKalPred(xPrev,SPrev,F,SQ);
    else
        [xPred,SPred]=sqrtDiscKalPred(xPrev,SPrev,F,SQ,u);
    end
    nm=cases{idx,1};
    emit(fid,nm,'xPrev',xPrev);emit(fid,nm,'SPrev',SPrev);emit(fid,nm,'F',F);
    emit(fid,nm,'SQ',SQ);emit(fid,nm,'u',u);
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'SPred',SPred);
end
fclose(fid);

%% infoFilterUpdate
fid=fopen(fullfile(OUTPUT_DIR,'filters_info_update.csv'),'w');
cases={ ...
    'cv2', [2;0.5], [10,1;1,4], 1.1, 0.1, [1,0]; ...
    'full3', randn(3,1), randPD(3), [0.7;2.2], randPD(2), randn(2,3); ...
    'noncovR', [0.3;-1.2;0.8;2.0], randPD(4), [1;-0.5], [0.3,0.1;0.1,0.2], [1,0,0,0;0,0,1,1]};
for idx=1:size(cases,1)
    [yPred,PInvPred,z,R,H]=deal(cases{idx,2:6});
    [yUpdate,PInvUpdate]=infoFilterUpdate(yPred,PInvPred,z,R,H);
    nm=cases{idx,1};
    emit(fid,nm,'yPred',yPred);emit(fid,nm,'PInvPred',PInvPred);emit(fid,nm,'z',z);
    emit(fid,nm,'R',R);emit(fid,nm,'H',H);
    emit(fid,nm,'yUpdate',yUpdate);emit(fid,nm,'PInvUpdate',PInvUpdate);
end
fclose(fid);

%% infoFilterDiscPred
fid=fopen(fullfile(OUTPUT_DIR,'filters_info_predict.csv'),'w');
cases={ ...
    'cv2_nou', [2;0.5], [10,1;1,4], Fcv, Qcv, []; ...
    'cv2_u', [2;0.5], [10,1;1,4], Fcv, Qcv, [0.1;-0.05]; ...
    'rand3', randn(3,1), randPD(3), F3, randPD(3)/10, []; ...
    'rand3_u', randn(3,1), randPD(3), F3, randPD(3)/10, randn(3,1)};
for idx=1:size(cases,1)
    [yPrev,PInvPrev,F,Q,u]=deal(cases{idx,2:6});
    if(isempty(u))
        [yPred,PInvPred]=infoFilterDiscPred(yPrev,PInvPrev,F,Q);
    else
        [yPred,PInvPred]=infoFilterDiscPred(yPrev,PInvPrev,F,Q,u);
    end
    nm=cases{idx,1};
    emit(fid,nm,'yPrev',yPrev);emit(fid,nm,'PInvPrev',PInvPrev);emit(fid,nm,'F',F);
    emit(fid,nm,'Q',Q);emit(fid,nm,'u',u);
    emit(fid,nm,'yPred',yPred);emit(fid,nm,'PInvPred',PInvPred);
end
fclose(fid);

%% HInfinityUpdate
fid=fopen(fullfile(OUTPUT_DIR,'filters_hinf.csv'),'w');
% QBar empty selects MATLAB's default (identity).
cases={ ...
    'defaultQBar', [1;1], [0.1,0.02;0.02,0.2], 1.15, 1/0.01, [1,0], 0.5, []; ...
    'customQBar', [1;1;0.5], randPD(3)/5, [1.1;0.4], inv([0.04,0;0,0.09]), [1,0,0;0,1,1], 2, [1,0.5,0;0,0.2,1]'*[1,0.5,0;0,0.2,1]; ...
    'twoStateFull', [2;-1], [0.5,0.1;0.1,0.4], [2.2;-0.7], inv([0.1,0.02;0.02,0.2]), eye(2), 1, []; ...
    'infeasible', [1;1], [0.1,0;0,0.1], 1.1, 1/0.01, [1,0], 50, []};
for idx=1:size(cases,1)
    [xPred,PPred,z,RInv,H,gammaVal,QBar]=deal(cases{idx,2:8});
    if(isempty(QBar))
        [xUpdate,PUpdate,innov,W]=HInfinityUpdate(xPred,PPred,z,RInv,H,gammaVal);
    else
        [xUpdate,PUpdate,innov,W]=HInfinityUpdate(xPred,PPred,z,RInv,H,gammaVal,QBar);
    end
    nm=cases{idx,1};
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'PPred',PPred);emit(fid,nm,'z',z);
    emit(fid,nm,'RInv',RInv);emit(fid,nm,'H',H);emit(fid,nm,'gammaVal',gammaVal);
    emit(fid,nm,'QBar',QBar);
    emit(fid,nm,'xUpdate',xUpdate);emit(fid,nm,'PUpdate',PUpdate);
    emit(fid,nm,'innov',innov);emit(fid,nm,'W',W);
end
fclose(fid);

%% cubKalUpdate
fid=fopen(fullfile(OUTPUT_DIR,'filters_cub_update.csv'),'w');
pA=[100;5;50;-2];PA=diag([25,4,25,4])+0.3;
cases={ ...
    'third_rbA', pA, PA, [105.2;0.45], diag([4,1e-4]), hRB, 'third'; ...
    'fifth_rbA', pA, PA, [105.2;0.45], diag([4,1e-4]), hRB, 'fifth'; ...
    'third_rbB', [-30;1;80;3], randPD(4)*10, [86.0;1.9], [3,0.01;0.01,2e-4], hRB, 'third'; ...
    'fifth_quad2', [4;2], [2,0.3;0.3,1], 1.9, 0.25, hQ, 'fifth'; ...
    'third_quad2', [4;2], [2,0.3;0.3,1], 1.9, 0.25, hQ, 'third'};
for idx=1:size(cases,1)
    [xPred,PPred,z,R,h]=deal(cases{idx,2:6});
    if(strcmp(cases{idx,7},'third'))
        [xi,w]=thirdOrderCubPoints(size(xPred,1),1);
        [xUpdate,PUpdate,innov,Pzz,W]=cubKalUpdate(xPred,PPred,z,R,h,xi,w);
    else
        [xUpdate,PUpdate,innov,Pzz,W]=cubKalUpdate(xPred,PPred,z,R,h);
        [xi,w]=fifthOrderCubPoints(size(xPred,1));
    end
    nm=cases{idx,1};
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'PPred',PPred);emit(fid,nm,'z',z);
    emit(fid,nm,'R',R);emit(fid,nm,'xi',xi);emit(fid,nm,'w',w);
    emit(fid,nm,'xUpdate',xUpdate);emit(fid,nm,'PUpdate',PUpdate);
    emit(fid,nm,'innov',innov);emit(fid,nm,'Pzz',Pzz);emit(fid,nm,'W',W);
end
fclose(fid);

%% discCubKalPred
fid=fopen(fullfile(OUTPUT_DIR,'filters_cub_predict.csv'),'w');
f4=@(x)[x(1)+T*x(2)+0.01*x(1)^2;x(2)-0.02*x(1);x(3)+T*x(4);x(4)+0.05*sin(x(3))];
x4=[1;0.5;-2;1];P4b=randPD(4);Q4=randPD(4)/20;
cases={ ...
    'third_nl4', x4, P4b, Q4, f4, 'third'; ...
    'fifth_nl4', x4, P4b, Q4, f4, 'fifth'; ...
    'third_nl2', [0.5;-1], [0.4,0.1;0.1,0.3], diag([0.01,0.02]), f2, 'third'; ...
    'fifth_nl2', [0.5;-1], [0.4,0.1;0.1,0.3], diag([0.01,0.02]), f2, 'fifth'};
for idx=1:size(cases,1)
    [xPrev,PPrev,Q,f]=deal(cases{idx,2:5});
    if(strcmp(cases{idx,6},'third'))
        [xi,w]=thirdOrderCubPoints(size(xPrev,1),1);
        [xPred,PPred]=discCubKalPred(xPrev,PPrev,f,Q,xi,w);
    else
        [xPred,PPred]=discCubKalPred(xPrev,PPrev,f,Q);
        [xi,w]=fifthOrderCubPoints(size(xPrev,1));
    end
    nm=cases{idx,1};
    emit(fid,nm,'xPrev',xPrev);emit(fid,nm,'PPrev',PPrev);emit(fid,nm,'Q',Q);
    emit(fid,nm,'xi',xi);emit(fid,nm,'w',w);
    emit(fid,nm,'xPred',xPred);emit(fid,nm,'PPred',PPred);
end
fclose(fid);

%% KalmanFIRSmootherCoeffs
fid=fopen(fullfile(OUTPUT_DIR,'filters_fir_coeffs.csv'),'w');
N=5;
Htv=zeros(1,2,N);Ftv=zeros(2,2,N-1);Rtv=zeros(1,1,N);Qtv=zeros(2,2,N-1);
for k=1:N
    Htv(:,:,k)=[1,0.1*k];
    Rtv(:,:,k)=0.05+0.02*k;
end
for k=1:(N-1)
    Tk=0.4+0.15*k;
    Ftv(:,:,k)=[1,Tk;0,1-0.05*k];
    Qtv(:,:,k)=0.1*[Tk^3/3,Tk^2/2;Tk^2/2,Tk]+0.01*eye(2);
end
N3=4;
H3s=randn(2,3,N3);F3s=zeros(3,3,N3-1);R3s=zeros(2,2,N3);Q3s=zeros(3,3,N3-1);
for k=1:N3
    R3s(:,:,k)=randPD(2);
end
for k=1:(N3-1)
    F3s(:,:,k)=eye(3)+0.2*randn(3);
    Q3s(:,:,k)=randPD(3)/5;
end
cases={'tv2',Htv,Ftv,Rtv,Qtv,[1,3,5]; 'full3',H3s,F3s,R3s,Q3s,[1,2,4]};
for idx=1:size(cases,1)
    [H,F,R,Q,kDs]=deal(cases{idx,2:6});
    for kD=kDs
        nm=sprintf('%s_kd%d',cases{idx,1},kD);
        [A,B,PkN]=KalmanFIRSmootherCoeffs(H,F,R,Q,kD);
        emit3(fid,nm,'H',H);emit3(fid,nm,'F',F);emit3(fid,nm,'R',R);emit3(fid,nm,'Q',Q);
        emit(fid,nm,'kD',kD);
        emit3(fid,nm,'A',A);emit3(fid,nm,'B',B);emit(fid,nm,'PkN',PkN);
    end
end
fclose(fid);

%% sqrtInfoBatchSmoother (shipped, index fix, index+control fix)
shimDir=tempname;
mkdir(shimDir);
cleanupObj=onCleanup(@()rmdir(shimDir,'s'));
src=fileread(which('sqrtInfoBatchSmoother'));
oldRead='Rw(:,:,curStep),Rwx(:,:,curStep),u(:,curStep),Gamma';
if(~contains(src,oldRead))
    error('sqrtInfoBatchSmoother source changed; update the shim patterns.');
end
shim=strrep(src,'sqrtInfoBatchSmoother','sqrtInfoBatchSmootherIdx');
idxSrc=strrep(shim,oldRead,'Rw(:,:,curStep+1),Rwx(:,:,curStep+1),u(:,curStep),Gamma');
idxuSrc=strrep(shim,oldRead,'Rw(:,:,curStep+1),Rwx(:,:,curStep+1),zeros(xDim,1),Gamma');
fidw=fopen(fullfile(shimDir,'sqrtInfoBatchSmootherIdx.m'),'w');fwrite(fidw,idxSrc);fclose(fidw);
idxuSrc=strrep(idxuSrc,'sqrtInfoBatchSmootherIdx','sqrtInfoBatchSmootherIdxU');
fidw=fopen(fullfile(shimDir,'sqrtInfoBatchSmootherIdxU.m'),'w');fwrite(fidw,idxuSrc);fclose(fidw);
addpath(shimDir);

fid=fopen(fullfile(OUTPUT_DIR,'filters_sqrt_info_smoother.csv'),'w');
Ns=5;
P0=[1,0.2;0.2,0.5];
SR1=chol(0.01,'lower');SQ2=chol(Qcv,'lower');
zcv=[0.05,1.1,1.95,3.02,4.1];
ucv=[0.1,-0.05,0.02,0.07;0.05,0.1,-0.1,0.0];
% Time-varying 3-state case with a non-identity Gamma and a single step kD.
N3=4;
H3s=randn(2,3,N3);F3s=zeros(3,3,N3-1);SR3s=zeros(2,2,N3);SQ3s=zeros(3,3,N3-1);
G3s=zeros(3,3,N3-1);
for k=1:N3
    SR3s(:,:,k)=chol(randPD(2),'lower');
end
for k=1:(N3-1)
    F3s(:,:,k)=eye(3)+0.2*randn(3);
    SQ3s(:,:,k)=chol(randPD(3)/5,'lower');
    G3s(:,:,k)=eye(3)+0.1*randn(3);
end
S03=chol(randPD(3),'lower');
cases={ ...
    'cv2_nou', [0;1], inv(chol(P0,'lower')), zcv, [], [1,0], Fcv, SR1, SQ2, [], []; ...
    'cv2_u', [0;1], inv(chol(P0,'lower')), zcv, ucv, [1,0], Fcv, SR1, SQ2, [], []; ...
    'tv3_gamma_kd3', randn(3,1), inv(S03), randn(2,N3), randn(3,N3-1), H3s, F3s, SR3s, SQ3s, G3s, 3};
for idx=1:size(cases,1)
    [x0,PInv0,z,u,H,F,SR,SQ,Gamma,kD]=deal(cases{idx,2:11});
    nm=cases{idx,1};
    yP=PInv0*x0;
    args={yP,PInv0,z,u,H,F,SR,SQ};
    if(~isempty(Gamma))
        args=[args,{Gamma,kD}];
    end
    emit(fid,nm,'ySqrtPred',yP);emit(fid,nm,'PInvSqrtPred',PInv0);emit(fid,nm,'z',z);
    emit(fid,nm,'u',u);emit3(fid,nm,'H',H);emit3(fid,nm,'F',F);emit3(fid,nm,'SR',SR);
    emit3(fid,nm,'SQ',SQ);emit3(fid,nm,'Gamma',Gamma);emit(fid,nm,'kD',kD);
    variants={'shipped',@sqrtInfoBatchSmoother;'idx',@sqrtInfoBatchSmootherIdx;'idxu',@sqrtInfoBatchSmootherIdxU};
    for v=1:size(variants,1)
        [yE,PE]=variants{v,2}(args{:});
        emit(fid,nm,[variants{v,1} '_y'],yE);
        emit3(fid,nm,[variants{v,1} '_PInv'],PE);
    end
end
fclose(fid);
disp('capture_filters done');

function P=randPD(n)
    A=randn(n);
    P=A*A'/n+0.5*eye(n);
    P=(P+P')/2;
end

function J=rangeBearingJacobian(x)
    r2=x(1)^2+x(3)^2;
    r=sqrt(r2);
    J=[x(1)/r,0,x(3)/r,0;
       -x(3)/r2,0,x(1)/r2,0];
end

function emit3(fid,name,key,M)
    if(isempty(M))
        emit(fid,name,key,[]);
        return;
    end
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
        if(isnan(v))
            fprintf(fid,',NaN');
        elseif(isinf(v))
            if(v>0)
                fprintf(fid,',Inf');
            else
                fprintf(fid,',-Inf');
            end
        else
            fprintf(fid,',%.17g',v);
        end
    end
    fprintf(fid,'\n');
end
