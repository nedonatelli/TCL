%CAPTURE_DYNAMIC_MODELS Capture MATLAB TCL reference values for the state
%transition matrices matched by:
%  FCoordTurn2D   f_coord_turn_2d  (state_type position_velocity[_omega])
%  FPolyKal       f_poly_kal
%  FGaussMarkov   f_singer         (order 2 only)
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. No MEX is built.
%
%FCoordTurn2D is called with its defaults (turnType 'TurnRate', discPoint 0,
%tauTurn=Inf, tauLinAccel=Inf) on a 5-element state x=[x;y;xdot;ydot;omega];
%the position and velocity values do not enter F, only omega and T do.
%FGaussMarkov is called with order=2 and every tau, T the test mirrors; T=0
%returns eye(xDim) in MATLAB.
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g. Scalars are 1x1. The case name carries no information the test relies
%on; it is the key T/omega/order/numDim/tau values that the test reads.
%
%dynamic_models_coord_turn.csv: T,omega -> F (5x5)
%dynamic_models_poly_kal.csv:   T,order,numDim -> F
%dynamic_models_gauss_markov.csv: T,tau,numDim -> F (order 2)

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

%% FCoordTurn2D
Ts=[0.1,1,3.7];
omegas=[0,1e-12,5e-11,1e-9,1e-6,0.05,-0.3,0.9,-2.2,pi/3];
fid=fopen(fullfile(OUTPUT_DIR,'dynamic_models_coord_turn.csv'),'w');
idx=0;
for T=Ts
    for omega=omegas
        F=FCoordTurn2D(T,[10;-4;3;-2;omega]);
        name=sprintf('ct%d',idx);
        emit(fid,name,'T',T);
        emit(fid,name,'omega',omega);
        emit(fid,name,'F',F);
        idx=idx+1;
    end
end
fclose(fid);

%% FPolyKal
fid=fopen(fullfile(OUTPUT_DIR,'dynamic_models_poly_kal.csv'),'w');
idx=0;
for order=0:3
    for numDim=1:3
        for T=[0.1,1,2.5]
            F=FPolyKal(T,(order+1)*numDim,order);
            name=sprintf('pk%d',idx);
            emit(fid,name,'T',T);
            emit(fid,name,'order',order);
            emit(fid,name,'numDim',numDim);
            emit(fid,name,'F',F);
            idx=idx+1;
        end
    end
end
fclose(fid);

%% FGaussMarkov, order 2
fid=fopen(fullfile(OUTPUT_DIR,'dynamic_models_gauss_markov.csv'),'w');
idx=0;
for numDim=1:3
    for tau=[5,20]
        for T=[0,0.01,0.1,1,3.7,25]
            F=FGaussMarkov(T,3*numDim,tau,2);
            name=sprintf('gm%d',idx);
            emit(fid,name,'T',T);
            emit(fid,name,'tau',tau);
            emit(fid,name,'numDim',numDim);
            emit(fid,name,'F',F);
            idx=idx+1;
        end
    end
end
fclose(fid);
disp('capture_dynamic_models done');

function emit(fid,name,key,M)
    fprintf(fid,'%s,%s,%d,%d',name,key,size(M,1),size(M,2));
    M=M.';
    for v=M(:).'
        fprintf(fid,',%.17g',v);
    end
    fprintf(fid,'\n');
end
