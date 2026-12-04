%CAPTURE_MULTIPLE_MODEL Capture MATLAB TCL reference values for
%multipleModelPred / multipleModelUpdate, ported as multiple_model_pred /
%multiple_model_update in pytcl/dynamic_estimation/imm.py.
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. Deterministic: the
%measurements are closed-form, so the test rebuilds every input.
%
%Models (T=1, measurement of 2-D position, R=0.5*I):
%  1 CV, state [x;y;vx;vy]                   (4 states, all mix)
%  2 CV with a velocity bias b in x, state [x;y;vx;vy;b], vx += b each
%    step, b a random walk                    (5 states, b does not mix)
%  3 CA, state [x;y;vx;vy;ax;ay]             (6 states, all 6 mix)
%IMM, AMM and GPB2 use these with numStateDims=[4;5;6],
%numMixDims=[4;4;6]. GPB1 needs one state space, so it uses three CV
%models with process noise q = 0.01, 1, 10.
%
%Steps 1..15; z is empty (missed detection) at steps 6 and 11.
%z_k = [3k + 2 sin(0.7k); 0.5k^2/10 + cos(0.4k)].
%
%multiple_model_imm_patched.csv repeats the IMM run with
%multipleModelUpdate.m patched: on a missed detection the IMM branch
%returns muPost=cBar/sum(cBar) instead of muPost=muPrev, as pytcl
%deliberately does (MATLAB's GPB1 and GPB2 branches already propagate the
%probabilities there). The patch goes to a temporary copy placed ahead of
%the TCL on the path.
%
%multiple_model.csv: one row per (algorithm, step): algorithm id (1 IMM,
%2 AMM, 3 GPB1, 4 GPB2), step, then mu (3), xMerged (4), PMerged (16,
%column-major), xPost (18 = 6x3, column-major; for GPB1 the 4 merged
%values then NaN) and PPost (108 = 6x6x3, column-major; for GPB1 the 16
%merged values then NaN). %.17g throughout.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

T=1;
F4=[1 0 T 0;0 1 0 T;0 0 1 0;0 0 0 1];
G4=[T^2/2 0;0 T^2/2;T 0;0 T];
Q4=@(q) q*(G4*G4');
F5=[F4,[0;0;T;0];zeros(1,4),1];
Q5=blkdiag(Q4(0.1),0.01);
F6=[1 0 T 0 T^2/2 0;0 1 0 T 0 T^2/2;0 0 1 0 T 0;0 0 0 1 0 T;0 0 0 0 1 0;0 0 0 0 0 1];
G6=[T^3/6 0;0 T^3/6;T^2/2 0;0 T^2/2;T 0;0 T];
Q6=0.05*(G6*G6');
R=0.5*eye(2);

transUnequal={@(x,P)linPred(x,P,F4,Q4(0.1)),@(x,P)linPred(x,P,F5,Q5),@(x,P)linPred(x,P,F6,Q6)};
transGPB1={@(x,P)linPred(x,P,F4,Q4(0.01)),@(x,P)linPred(x,P,F4,Q4(1)),@(x,P)linPred(x,P,F4,Q4(10))};
h=@(x,P,z,R)linUpdate(x,P,z,R);

Lambda=[0.90 0.05 0.05;0.05 0.90 0.05;0.10 0.10 0.80];
numStateDims=[4;5;6];
numMixDims=[4;4;6];
mu0=[0.5;0.3;0.2];

x0=zeros(6,3);
x0(1:4,1)=[0;0;3;0];
x0(1:5,2)=[0;0;3;0;0];
x0(1:6,3)=[0;0;3;0;0;0.1];
P0=zeros(6,6,3);
P0(1:4,1:4,1)=diag([1 1 0.5 0.5]);
P0(1:5,1:5,2)=diag([1 1 0.5 0.5 0.1]);
P0(1:6,1:6,3)=diag([1 1 0.5 0.5 0.05 0.05]);

numSteps=15;
missed=[6,11];
fid=fopen(fullfile(OUTPUT_DIR,'multiple_model.csv'),'w');
runAlgs(fid,1:4,transUnequal,transGPB1,h,Lambda,numStateDims,numMixDims,mu0,x0,P0,R,numSteps,missed);
fclose(fid);

patchDir=fullfile(tempdir,'pytcl_mm_patched');
if(~exist(patchDir,'dir')), mkdir(patchDir); end
orig=fileread(which('multipleModelUpdate'));
target=sprintf('            PPostSet=PPredSet;\n            muPost=muPrev;\n        else\n            %%%%Perform mode-matched filtering on the mixed estimates.');
patched=strrep(orig,target,strrep(target,'muPost=muPrev;','muPost=cBar/sum(cBar);'));
assert(~strcmp(orig,patched),'patch target not found -- upstream changed?');
assert(numel(strfind(patched,'muPost=cBar/sum(cBar);'))==1);
pf=fopen(fullfile(patchDir,'multipleModelUpdate.m'),'w'); fwrite(pf,patched); fclose(pf);
addpath(patchDir);
fid=fopen(fullfile(OUTPUT_DIR,'multiple_model_imm_patched.csv'),'w');
runAlgs(fid,1,transUnequal,transGPB1,h,Lambda,numStateDims,numMixDims,mu0,x0,P0,R,numSteps,missed);
fclose(fid);
rmpath(patchDir);

function runAlgs(fid,algIds,transUnequal,transGPB1,h,Lambda,numStateDims,numMixDims,mu0,x0,P0,R,numSteps,missed)
algs={'IMM','AMM','GPB1','GPB2'};
for algId=algIds
    alg=algs{algId};
    mu=mu0;
    if(strcmp(alg,'GPB1'))
        x=[0;0;3;0];
        P=diag([1 1 0.5 0.5]);
        trans=transGPB1;
        nsd=[];nmd=[];
    else
        x=x0;P=P0;
        trans=transUnequal;
        nsd=numStateDims;nmd=numMixDims;
    end
    for k=1:numSteps
        if(strcmp(alg,'GPB1'))
            [xPred,PPred]=multipleModelPred(alg,x,P,trans);
        else
            [xPred,PPred]=multipleModelPred(alg,x,P,trans,nsd,nmd);
        end
        if(any(k==missed))
            z=[];
        else
            z=[3*k+2*sin(0.7*k);0.5*k^2/10+cos(0.4*k)];
        end
        if(strcmp(alg,'GPB1'))
            [x,P,mu,xM,PM]=multipleModelUpdate(alg,xPred,PPred,z,R,h,mu,Lambda);
            xOut=[x(:);NaN(14,1)];
            POut=[P(:);NaN(92,1)];
        else
            [x,P,mu,xM,PM]=multipleModelUpdate(alg,xPred,PPred,z,R,h,mu,Lambda,nsd,nmd);
            xOut=x(:);
            POut=P(:);
        end
        vals=[algId,k,mu(:)',xM(:)',PM(:)',xOut',POut'];
        fprintf(fid,'%.17g',vals(1));
        fprintf(fid,',%.17g',vals(2:end));
        fprintf(fid,'\n');
    end
end
end

function [xPred,PPred]=linPred(x,P,F,Q)
    xPred=F*x;
    PPred=F*P*F'+Q;
end

function [xUpd,PUpd,innov,S]=linUpdate(x,P,z,R)
    n=length(x);
    H=[eye(2),zeros(2,n-2)];
    S=H*P*H'+R;
    K=P*H'/S;
    innov=z-H*x;
    xUpd=x+K*innov;
    PUpd=P-K*S*K';
end
