function [slipvec,resdata,VR] = lin_inv_for_a_given_geometry(subloc,subdisp,trired,p,q,r,data_sigma,smooth_factor,rake)

%parameters
%subloc:locations for observations
%subdisp: displacements at the e n u components
%

%part I, calculating the matrix of Green's function
[greens,datavector] = grn_func_GPS(subloc,subdisp,trired,p,q,r,rake);

%part II, assembling kenel matrix
L = laplacian(trired,p,q,r);
laplac = [L zeros(size(L));zeros(size(L)) L];
WL = 1/(smooth_factor)*laplac;
zeros_mat = zeros(size(WL,1),1);

%for data covarience matrix, we assume a unit matrix
data_cov = eye(length(datavector));
K        = chol(data_cov);
K_       = data_sigma*K;
W        = inv(K_);
Wd       = W*datavector;
WG       = W*greens;


dcom     = [Wd;zeros_mat];
Gcom     = [WG;WL];


options = optimoptions('lsqlin','display','off','Algorithm','interior-point');

[slipvec,resnorm,residual] = lsqlin(Gcom ,dcom ,[],[],[],[],[],[],[],options);

%slipvec = pinv(tikhA)* Amat'* Bmat; 

objfunc = (greens*slipvec-datavector)'*(greens*slipvec-datavector);
% objfunc = (Gcom*slipvec-dcom)'*(Gcom*slipvec-dcom);

lapfunc = (laplac*slipvec)'*(laplac*slipvec);

resdata = (greens*slipvec-datavector); 
reslap = laplac*slipvec;

%compute ABIC
% A = calcABIC(greens,laplac,slipvec,datavector,musq);
% A = calcABIC(greens,laplac,slipvec,objfunc,lapfunc,datavector,musq);
VR = 1- objfunc/(datavector'*datavector);
end