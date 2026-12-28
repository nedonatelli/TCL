%CAPTURE_DISTRIBUTIONS Capture MATLAB TCL reference values for the
%distribution classes and special functions matched by pytcl:
%  BetaD, ChiSquareD, ExponentialD,     statistics.distributions.Beta,
%  GammaD, GaussianD, PoissonD,         ChiSquared, Exponential, Gamma,
%  StudentTD, UniformD, VonMisesD,      Gaussian (and MultivariateGaussian),
%  WishartD                             Poisson, StudentT, Uniform, VonMises,
%                                       Wishart
%  GaussianMixtureD                     clustering.gaussian_mixture.GaussianMixture
%  erfI, fallingFactorial, polygamma    special_functions erfi,
%                                       falling_factorial, polygamma
%  vec                                  core.array_utils.vec
%
%Captured with MATLAB R2026a against matlab-tcl a9acd8f; all are .m files and
%ran as shipped. Only the methods pytcl also has are captured (mean, var or
%cov, PDF/PMF, logPDF, CDF, invCDF); the noncentral and generalized
%parameters MATLAB adds (ChiSquareD lambda and alpha, GammaD lambda) are left
%at their central defaults.
%
%Format: one line per quantity, case,key,nRow,nCol,v1,v2,... values row-major,
%%.17g. Files:
%  dist_univariate.csv   one case per distribution: params, x, pdf, cdf, p,
%                        invcdf, mean, var (keys present where MATLAB has
%                        the method)
%  dist_multivariate.csv GaussianD and GaussianMixtureD PDFs, WishartD
%  special_functions.csv erfI, fallingFactorial, polygamma, vec

if(~exist('OUTPUT_DIR','var'))
    error('Set OUTPUT_DIR before running.');
end

p=[1e-10,0.01,0.25,0.5,0.9,0.999];

fid=fopen(fullfile(OUTPUT_DIR,'dist_univariate.csv'),'w');

a=2.5; b=1.5; x=[0,0.05,0.3,0.5,0.9,1];
writeQ(fid,'beta','params',[a,b]);
writeQ(fid,'beta','x',x);
writeQ(fid,'beta','pdf',BetaD.PDF(x,a,b));
writeQ(fid,'beta','cdf',BetaD.CDF(x,a,b));
writeQ(fid,'beta','mean',BetaD.mean(a,b));
writeQ(fid,'beta','var',BetaD.var(a,b));

nu=3.5; x=[0.1,1,3,10,40];
writeQ(fid,'chi2','params',nu);
writeQ(fid,'chi2','x',x);
writeQ(fid,'chi2','pdf',ChiSquareD.PDF(x,nu));
writeQ(fid,'chi2','cdf',ChiSquareD.CDF(x,nu));
writeQ(fid,'chi2','p',p);
writeQ(fid,'chi2','invcdf',ChiSquareD.invCDF(p,nu));
writeQ(fid,'chi2','mean',ChiSquareD.mean(nu));
writeQ(fid,'chi2','var',ChiSquareD.var(nu));

lambda=0.7; x=[1e-10,0.5,2,10,60];
writeQ(fid,'expon','params',lambda);
writeQ(fid,'expon','x',x);
writeQ(fid,'expon','pdf',ExponentialD.PDF(x,lambda));
writeQ(fid,'expon','cdf',ExponentialD.CDF(x,lambda));
writeQ(fid,'expon','p',p);
writeQ(fid,'expon','invcdf',ExponentialD.invCDF(p,lambda));
writeQ(fid,'expon','mean',ExponentialD.mean(lambda));
writeQ(fid,'expon','var',ExponentialD.var(lambda));

k=2.3; theta=1.7; x=[0.01,0.5,2,6,30];
writeQ(fid,'gamma','params',[k,theta]);
writeQ(fid,'gamma','x',x);
writeQ(fid,'gamma','pdf',GammaD.PDF(x,k,theta));
writeQ(fid,'gamma','cdf',GammaD.CDF(x,k,theta));
writeQ(fid,'gamma','p',p);
writeQ(fid,'gamma','invcdf',GammaD.invCDF(p,k,theta));
writeQ(fid,'gamma','mean',GammaD.mean(k,theta));
writeQ(fid,'gamma','var',GammaD.var(k,theta));

mu=1.2; v=2.5; x=[-12,-3,0,1.2,4,9];
writeQ(fid,'gauss','params',[mu,v]);
writeQ(fid,'gauss','x',x);
writeQ(fid,'gauss','pdf',GaussianD.PDF(x,mu,v));
writeQ(fid,'gauss','logpdf',GaussianD.logPDF(x,mu,v));
writeQ(fid,'gauss','cdf',GaussianD.CDF(x,mu,v));
writeQ(fid,'gauss','p',p);
writeQ(fid,'gauss','invcdf',GaussianD.invCDF(p,mu,v));
writeQ(fid,'gauss','mean',GaussianD.mean(mu));
writeQ(fid,'gauss','var',GaussianD.cov(v));

lambda=3.3; x=[0,1,2,3,5,8,20];
writeQ(fid,'poisson','params',lambda);
writeQ(fid,'poisson','x',x);
writeQ(fid,'poisson','pdf',PoissonD.PMF(x,lambda));
writeQ(fid,'poisson','cdf',PoissonD.CDF(x,lambda));
writeQ(fid,'poisson','mean',PoissonD.mean(lambda));
writeQ(fid,'poisson','var',PoissonD.var(lambda));

nu=4.5; mu=0.5; sigma=2; x=[-20,-3,0,0.5,2,7];
pdfVals=zeros(size(x));
for i=1:numel(x)
    pdfVals(i)=StudentTD.PDF(x(i),mu,sigma^2,nu);
end
writeQ(fid,'studentt','params',[nu,mu,sigma]);
writeQ(fid,'studentt','x',x);
writeQ(fid,'studentt','pdf',pdfVals);
writeQ(fid,'studentt','cdf',StudentTD.CDF(x,nu,mu,sigma));
writeQ(fid,'studentt','p',p);
writeQ(fid,'studentt','invcdf',StudentTD.invCDF(p,nu,mu,sigma));
writeQ(fid,'studentt','mean',StudentTD.mean(mu,nu));
writeQ(fid,'studentt','var',StudentTD.cov(sigma^2,nu));

bounds=[-1;3]; x=[-2,-1,0,2.5,3,4];
writeQ(fid,'uniform','params',bounds.');
writeQ(fid,'uniform','x',x);
writeQ(fid,'uniform','pdf',UniformD.PDF(x,bounds).');
writeQ(fid,'uniform','cdf',UniformD.CDF(x,bounds));
writeQ(fid,'uniform','mean',UniformD.mean(bounds));
writeQ(fid,'uniform','var',UniformD.cov(bounds));

%MATLAB's VonMisesD.CDF integrates from -pi by default; pytcl follows
%scipy, which integrates from mu-pi. Both conventions are captured.
mu=0.8; kappa=2.5; x=[-3,-1,0,0.8,2,3.1];
writeQ(fid,'vonmises','params',[mu,kappa]);
writeQ(fid,'vonmises','x',x);
writeQ(fid,'vonmises','pdf',VonMisesD.PDF(x,mu,kappa));
writeQ(fid,'vonmises','cdf',VonMisesD.CDF(x,mu,kappa));
writeQ(fid,'vonmises','cdfFromMuMinusPi',VonMisesD.CDF(x,mu,kappa,mu-pi));
writeQ(fid,'vonmises','var',VonMisesD.circVar(kappa));
fclose(fid);

fid=fopen(fullfile(OUTPUT_DIR,'dist_multivariate.csv'),'w');
mu=[1;-2]; Sigma=[2,0.6;0.6,1]; z=[1,0,3,-4;-2,0,1,2];
writeQ(fid,'mvn','mu',mu.');
writeQ(fid,'mvn','Sigma',Sigma);
writeQ(fid,'mvn','z',z.');
writeQ(fid,'mvn','pdf',GaussianD.PDF(z,mu,Sigma));
writeQ(fid,'mvn','logpdf',GaussianD.logPDF(z,mu,Sigma).');

w=[0.3;0.7]; mus=[0,2;1,-1];
Sigmas=cat(3,[1,0.2;0.2,0.5],[0.7,-0.3;-0.3,1.5]);
[covMat,meanVal]=GaussianMixtureD.cov(w,mus,Sigmas);
writeQ(fid,'gmm','w',w.');
writeQ(fid,'gmm','mu',mus.');
writeQ(fid,'gmm','Sigma1',Sigmas(:,:,1));
writeQ(fid,'gmm','Sigma2',Sigmas(:,:,2));
writeQ(fid,'gmm','z',z.');
writeQ(fid,'gmm','pdf',GaussianMixtureD.PDF(z,w,mus,Sigmas));
writeQ(fid,'gmm','mean',GaussianMixtureD.mean(w,mus).');
writeQ(fid,'gmm','cov',covMat);
writeQ(fid,'gmm','meanFromCov',meanVal.');

A=[1.5,0.4;0.4,0.8]; nu=5; X=[4,1;1,3];
writeQ(fid,'wishart','A',A);
writeQ(fid,'wishart','nu',nu);
writeQ(fid,'wishart','X',X);
writeQ(fid,'wishart','pdf',WishartD.PDF(X,A,nu));
writeQ(fid,'wishart','mean',WishartD.mean(A,nu));
fclose(fid);

fid=fopen(fullfile(OUTPUT_DIR,'special_functions.csv'),'w');
x=[-2,-0.5,0,0.3,1,3,10];
writeQ(fid,'erfi','x',x);
writeQ(fid,'erfi','val',real(erfI(x)));
writeQ(fid,'erfi','imag',imag(erfI(x)));
zc=[0.5+0.5i,-1+2i,3-0.25i];
writeQ(fid,'erfiComplex','re',real(zc));
writeQ(fid,'erfiComplex','im',imag(zc));
writeQ(fid,'erfiComplex','valRe',real(erfI(zc)));
writeQ(fid,'erfiComplex','valIm',imag(erfI(zc)));

%[x,n]: integer cases, a non-integer x, n = 0, n past x (an exact zero for
%integer x), and a non-integer x with x-n+1 < 0. MATLAB's gammaln rejects
%x < -1, so negative x is not captured.
ff=[5,3; 7.5,2; 10,0; 20,10; 3,5; 2.5,5];
vals=zeros(size(ff,1),1);
for i=1:size(ff,1)
    vals(i)=fallingFactorial(ff(i,1),ff(i,2));
end
writeQ(fid,'falling','xn',ff);
writeQ(fid,'falling','val',vals);

x=[0.5,1,2.5,10,-0.5,-2.3];
for k=0:3
    name=sprintf('polygamma%d',k);
    writeQ(fid,name,'x',x);
    writeQ(fid,name,'val',polygamma(k,x));
end

A=[1,2;3,4;5,6];
writeQ(fid,'vec','A',A);
writeQ(fid,'vec','val',vec(A).');
fclose(fid);

function writeQ(fid,name,key,M)
    fprintf(fid,'%s,%s,%d,%d',name,key,size(M,1),size(M,2));
    M=M.';
    for v=M(:).'
        fprintf(fid,',%.17g',v);
    end
    fprintf(fid,'\n');
end
