%CAPTURE_GAUSS_CUBATURE Capture MATLAB TCL reference values for the
%Gaussian-weight cubature point generators in
%pytcl/mathematical_functions/numerical_integration/cubature_points.py,
%matched by:
%  secondOrderCubPoints          second_order_cubature_points
%  fifthOrderCubPoints           fifth_order_cubature_points (algorithm 3 only)
%  fourteenthOrderCubPoints      fourteenth_order_cubature_points
%  spherSurfPoints2GaussPoints   sphere_surface_to_gauss_points
%  arbOrderGaussCubPoints        spherical_radial_points
%  thirdOrderStudentTCubPoints   student_t_cubature_points
%  GenzKeisterPoints             genz_keister_points
%  transformCubPoints            transform_cubature_points
%  calcCubPointMoments           cubature_point_moments
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f. No MEX is built.
%
%fifthOrderCubPoints is captured with algorithm 3 (Stroud's E_n^{r^2} 5-2,
%2*numDim^2+1 points), the rule pytcl implements (MATLAB's algorithm 3 errors at
%numDim==1, so numDim=2:6 is captured). MATLAB's default is
%algorithm 0 for numDim>=3, 2 for numDim==2 and 14 for numDim==1.
%
%Points are written in MATLAB's orientation: xi is numDim x numPoints and w is
%numPoints x 1. Inputs are written next to the outputs. The functions that
%take a randomize flag are run with it false (the default).
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g. The h functions of calcCubPointMoments are mirrored in
%tests/unit/test_cubature_points.py.

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

%% secondOrderCubPoints
cases={ ...
    1,[],[]; 2,[],[]; 3,[],[]; 5,[],[]; ...
    3,0.5,[]; 3,0.2,[]; 4,[],1.5; 3,[],0.7; 3,1/3,0.5; 2,0.9,0.6; 4,0.4,1.5};
fid=fopen(fullfile(OUTPUT_DIR,'cubature_second_order.csv'),'w');
for idx=1:size(cases,1)
    [numDim,w0,alpha]=deal(cases{idx,:});
    [xi,w]=secondOrderCubPoints(numDim,w0,alpha);
    name=sprintf('so%d',idx);
    emit(fid,name,'numDim',numDim);
    emit(fid,name,'w0',valOrDefault(w0,1/3));
    emit(fid,name,'alpha',valOrDefault(alpha,1));
    emit(fid,name,'xi',xi);
    emit(fid,name,'w',w);
end
fclose(fid);

%% fifthOrderCubPoints, algorithm 3
fid=fopen(fullfile(OUTPUT_DIR,'cubature_fifth_order.csv'),'w');
for numDim=2:6
    [xi,w]=fifthOrderCubPoints(numDim,3);
    name=sprintf('fo%d',numDim);
    emit(fid,name,'numDim',numDim);
    emit(fid,name,'xi',xi);
    emit(fid,name,'w',w);
end
fclose(fid);

%% fourteenthOrderCubPoints
fid=fopen(fullfile(OUTPUT_DIR,'cubature_fourteenth_order.csv'),'w');
betas=[0,1,2,3,-1,-2];
for idx=1:length(betas)
    [xi,w]=fourteenthOrderCubPoints(3,betas(idx));
    name=sprintf('fto%d',idx);
    emit(fid,name,'beta',betas(idx));
    emit(fid,name,'xi',xi);
    emit(fid,name,'w',w);
end
%The default beta is 0.
[xi,w]=fourteenthOrderCubPoints(3);
emit(fid,'ftodef','xi',xi);
emit(fid,'ftodef','w',w);
fclose(fid);

%% spherSurfPoints2GaussPoints
[x3,w3]=thirdOrderSpherSurfCubPoints(3);
[x3d4,w3d4]=thirdOrderSpherSurfCubPoints(4);
[x5,w5]=fifthOrderSpherSurfCubPoints(3);
[x5d2,w5d2]=fifthOrderSpherSurfCubPoints(2);
[x7,w7]=seventhOrderSpherSurfCubPoints(3);
[x14,w14]=fourteenthOrderSpherSurfCubPoints(3);
cases={ ...
    x3,w3,3,0; x3,w3,3,1; x3,w3,3,2; x3d4,w3d4,3,0; ...
    x5,w5,5,0; x5,w5,5,1; x5d2,w5d2,5,0; ...
    x7,w7,7,0; x7,w7,7,2; ...
    x14,w14,14,0; x14,w14,14,1; x14,w14,14,3; x14,w14,14,-1};
fid=fopen(fullfile(OUTPUT_DIR,'cubature_spher_surf.csv'),'w');
for idx=1:size(cases,1)
    [xiSurf,wSurf,order,beta]=deal(cases{idx,:});
    [xi,w]=spherSurfPoints2GaussPoints(xiSurf,wSurf,order,beta);
    name=sprintf('ss%d',idx);
    emit(fid,name,'xiSurf',xiSurf);
    emit(fid,name,'wSurf',wSurf);
    emit(fid,name,'order',order);
    emit(fid,name,'beta',beta);
    emit(fid,name,'xi',xi);
    emit(fid,name,'w',w);
end
%The default beta is 0.
[xi,w]=spherSurfPoints2GaussPoints(x5,w5,5);
emit(fid,'ssdef','xiSurf',x5);
emit(fid,'ssdef','wSurf',w5);
emit(fid,'ssdef','order',5);
emit(fid,'ssdef','xi',xi);
emit(fid,'ssdef','w',w);
fclose(fid);

%% arbOrderGaussCubPoints, algorithms 0 (default) and 1
cases={2,2,0,0; 2,3,0,0; 2,4,0,0; 3,2,0,0; 3,3,0,0; 3,4,0,0; 4,2,0,0; 4,3,0,0; ...
       2,3,1,0; 3,2,1,0; 3,3,2,0; 4,2,1,0; 2,2,-1,0; ...
       2,3,0,1; 3,3,0,1; 3,2,2,1};
fid=fopen(fullfile(OUTPUT_DIR,'cubature_arb_order.csv'),'w');
for idx=1:size(cases,1)
    [numDim,n,beta,alg]=deal(cases{idx,:});
    [xi,w]=arbOrderGaussCubPoints(numDim,n,beta,alg);
    name=sprintf('ao%d',idx);
    emit(fid,name,'numDim',numDim);
    emit(fid,name,'n',n);
    emit(fid,name,'beta',beta);
    emit(fid,name,'algorithm',alg);
    emit(fid,name,'xi',xi);
    emit(fid,name,'w',w);
end
fclose(fid);

%% thirdOrderStudentTCubPoints
cases={ ...
    [0],[1],5; ...
    [0;0],eye(2),2.5; ...
    [0;0;0],eye(3),6; ...
    [1;-2],[0.7,0;0.3,1.1],4; ...
    [3;0;-1],[1,0,0;0.2,0.8,0;-0.4,0.5,1.3],30};
fid=fopen(fullfile(OUTPUT_DIR,'cubature_student_t.csv'),'w');
for idx=1:size(cases,1)
    [mu,SR,nu]=deal(cases{idx,:});
    [xi,w]=thirdOrderStudentTCubPoints(mu,SR,nu);
    name=sprintf('st%d',idx);
    emit(fid,name,'mu',mu);
    emit(fid,name,'SR',SR);
    emit(fid,name,'nu',nu);
    emit(fid,name,'xi',xi);
    emit(fid,name,'w',w);
end
fclose(fid);

%% GenzKeisterPoints
%{numDim,m,algorithm,epsVal}; epsVal [] is MATLAB's default eps(1).
cases={ ...
    1,1,0,[]; 1,3,0,[]; 1,17,0,[]; 2,1,0,[]; 2,2,0,[]; 2,4,0,[]; 2,7,0,[]; ...
    2,15,0,[]; 3,2,0,[]; 3,3,0,[]; 3,5,0,[]; 4,3,0,[]; 5,2,0,[]; ...
    1,15,1,[]; 2,4,1,[]; 2,15,1,[]; 3,3,1,[]; 3,6,1,[]; 4,2,1,[]; ...
    2,4,0,1e-3; 3,3,1,1e-2; 2,4,0,0};
fid=fopen(fullfile(OUTPUT_DIR,'cubature_genz_keister.csv'),'w');
for idx=1:size(cases,1)
    [numDim,m,alg,epsVal]=deal(cases{idx,:});
    [xi,w]=GenzKeisterPoints(numDim,m,alg,epsVal);
    name=sprintf('gk%d',idx);
    emit(fid,name,'numDim',numDim);
    emit(fid,name,'m',m);
    emit(fid,name,'algorithm',alg);
    emit(fid,name,'epsVal',valOrDefault(epsVal,eps(1)));
    emit(fid,name,'xi',xi);
    emit(fid,name,'w',w);
end
%The default algorithm is 0.
[xi,w]=GenzKeisterPoints(3,3);
emit(fid,'gkdef','xi',xi);
emit(fid,'gkdef','w',w);
fclose(fid);

%% transformCubPoints
xi3=[0,1.5,-1.5,0.3,-0.8,2.1,0; 0,0.2,1.1,-1.7,0.9,-0.4,0; 0,-1,0.5,0.8,1.2,-0.6,0];
cases={ ...
    xi3(1:2,:),[1;-2],[0.8,0;0.3,0.5]; ...
    xi3,[10;0;-5],[1,0,0;0.2,0.8,0;-0.1,0.3,0.6]; ...
    xi3,[0.5;0.5;0.5],[1,-0.4,0.2;0.7,0.3,-0.9;0.1,0.6,1.4]};
fid=fopen(fullfile(OUTPUT_DIR,'cubature_transform.csv'),'w');
for idx=1:size(cases,1)
    [xi,mu,S]=deal(cases{idx,:});
    xiT=transformCubPoints(xi,mu,S);
    name=sprintf('tr%d',idx);
    emit(fid,name,'xi',xi);
    emit(fid,name,'mu',mu);
    emit(fid,name,'S',S);
    emit(fid,name,'xiT',xiT);
end
fclose(fid);

%% calcCubPointMoments
h1=@(x)[x(1,:)+0.5*x(2,:);x(2,:).^2];
h2=@(x)[sqrt(sum(x.^2,1));atan2(x(2,:),x(1,:));x(3,:)];
h3=@(x)[x(1,:).*x(2,:);sin(x(1,:));x(1,:)+x(2,:)];
h4=@(x)[x(1,:).*x(3,:);x(2,:)+sin(x(3,:))];
[xiA,wA]=secondOrderCubPoints(2);
[xiB,wB]=fifthOrderCubPoints(3,3);
[xiC,wC]=secondOrderCubPoints(2,0.5,0.8);
cases={ ...
    [2;-1],[0.8,0;0.3,0.5],h1,xiA,wA; ...
    [10;5;3],[1,0,0;0.2,0.8,0;-0.1,0.3,0.6],h2,xiB,wB; ...
    [0.5;1.2],[0.4,0;0.1,0.3],h3,xiC,wC; ...
    [1;2;-1],[0.9,0,0;0.1,0.7,0;0.2,-0.3,0.5],h4,[],[]};
fid=fopen(fullfile(OUTPUT_DIR,'cubature_moments.csv'),'w');
for idx=1:size(cases,1)
    [z,S,h,xi,w]=deal(cases{idx,:});
    [mu,P]=calcCubPointMoments(z,S,h,xi,w);
    name=sprintf('cm%d',idx);
    if(isempty(xi))
        %MATLAB's own default points; written so pytcl can be handed them.
        [xi,w]=fifthOrderCubPoints(size(z,1));
        emit(fid,name,'default',1);
    else
        emit(fid,name,'default',0);
    end
    emit(fid,name,'z',z);
    emit(fid,name,'S',S);
    emit(fid,name,'xi',xi);
    emit(fid,name,'w',w);
    emit(fid,name,'mu',mu);
    emit(fid,name,'P',P);
end
fclose(fid);
disp('capture_gauss_cubature done');

function v=valOrDefault(v,d)
    if(isempty(v))
        v=d;
    end
end

function emit(fid,name,key,M)
    fprintf(fid,'%s,%s,%d,%d',name,key,size(M,1),size(M,2));
    M=M.';
    for v=M(:).'
        fprintf(fid,',%.17g',v);
    end
    fprintf(fid,'\n');
end
