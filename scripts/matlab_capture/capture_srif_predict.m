%CAPTURE_SRIF_PREDICT Capture MATLAB TCL reference values for the square-root
%information prediction with a singular square-root information matrix,
%ported as the singular branch of srif_predict (_srif_predict_qr) in
%pytcl/dynamic_estimation/information_filter.py.
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f, from
%sqrtInfoFilterDiscPred (Dynamic_Estimation/State_Propagation/Discrete_Time/
%sqrtInfoFilterDiscPred.m), u = 0, Gamma = I.
%
%QR sign conventions differ between LAPACK builds and the state is not
%defined (the information is singular), so each file stores sign-invariant
%quantities: row 1 is the predicted information vector T'*ySqrt, rows
%2..end the predicted information matrix T'*T. %.17g. Inputs are mirrored
%verbatim in tests/validation/test_information_filter_guards.py.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

%2-state, second component unknown.
PInvSqrt=[1,0;0,0];
ySqrt=[2;0];
F=[1,0.5;0,1];
Q=diag([0.01,0.02]);
captureCase(OUTPUT_DIR,'2state',ySqrt,PInvSqrt,F,Q);

%3-state, rank-2 square-root information with a correlated Q.
PInvSqrt=[2,0.5,0;0,1,-0.3;0,0,0];
ySqrt=[1;-0.5;0];
F=[1,0.1,0;0,1,0.1;0.05,0,1];
Q=[0.04,0.01,0;0.01,0.03,0.005;0,0.005,0.02];
captureCase(OUTPUT_DIR,'3state',ySqrt,PInvSqrt,F,Q);

function captureCase(outDir,name,ySqrt,PInvSqrt,F,Q)
    SQ=chol(Q,'lower');
    [ySqrtPred,PInvSqrtPred]=sqrtInfoFilterDiscPred(ySqrt,PInvSqrt,F,SQ);
    M=[(PInvSqrtPred'*ySqrtPred)';PInvSqrtPred'*PInvSqrtPred];
    fid=fopen(fullfile(outDir,['srif_predict_',name,'.csv']),'w');
    for r=1:size(M,1)
        fprintf(fid,'%.17g',M(r,1));
        fprintf(fid,',%.17g',M(r,2:end));
        fprintf(fid,'\n');
    end
    fclose(fid);
end
