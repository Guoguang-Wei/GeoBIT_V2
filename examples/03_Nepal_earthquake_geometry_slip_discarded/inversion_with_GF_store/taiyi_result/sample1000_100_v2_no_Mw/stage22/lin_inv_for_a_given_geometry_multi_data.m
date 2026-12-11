% function [slipvec,resdata,VR] = lin_inv_for_a_given_geometry(subloc,subdisp,trired,p,q,r,data_sigma,smooth_factor,rake)
function [slipvec,resdata,VR] = lin_inv_for_a_given_geometry(GNSSdata,InSARdata1,InSARdata2,InSARdata3,GNSSdata_cov,InSARdata1_cov,InSARdata2_cov,InSARdata3_cov,trired,p,q,r,data_sigma1,data_sigma2,data_sigma3,data_sigma4,smooth_factor,rake)

%parameters
%subloc:locations for observations
%subdisp: displacements at the e n u components
%

%part I, calculating the matrix of Green's function
%GNSS
subloc  = GNSSdata(:,1:3);
subdisp = GNSSdata(:,4:6);
[greens_gps,datavector_gps] = grn_func_GPS(subloc,subdisp,trired,p,q,r,rake);
%InSAR data1
[greens_insar1,datavector_insar1] = grn_func_InSAR(InSARdata1(:,1:3),InSARdata1(:,7),trired,p,q,r,rake,InSARdata1(:,4:6));
%InSAR data2
[greens_insar2,datavector_insar2] = grn_func_InSAR(InSARdata2(:,1:3),InSARdata2(:,7),trired,p,q,r,rake,InSARdata2(:,4:6));
%InSAR data3
[greens_insar3,datavector_insar3] = grn_func_InSAR(InSARdata3(:,1:3),InSARdata3(:,7),trired,p,q,r,rake,InSARdata3(:,4:6));

%greens_gps(:,:)=0;
% greens_insar1(:,:)=0;
%greens_insar2(:,:)=0;
%greens_insar3(:,:)=0;

%part II, assembling kenel matrix
L = laplacian(trired,p,q,r);
% L = laplacian_o(trired,p,q,r);
laplac = [L zeros(size(L));zeros(size(L)) L];
WL = 1/(smooth_factor)*laplac;
zeros_mat = zeros(size(WL,1),1);

%for data covarience matrix, we assume a unit matrix
%gps
% data_cov_gps = eye(length(datavector_gps));
data_cov_gps = GNSSdata_cov.gnss_cov_matrix;

K        = chol(data_cov_gps,'lower');
K_       = data_sigma4*K;
% W        = inv(K_);
Wd_gps       = K_\datavector_gps;
WG_gps       = K_\greens_gps;




%insar1
% data_cov_insar1 = eye(length(datavector_insar1));
data_cov_insar1 = InSARdata1_cov.cov_matrix_T047;


K           = chol(data_cov_insar1,'lower');%keep consistence with python 
K_          = data_sigma1*K;
% W           = inv(K_);
% Wd_insar1   = W*datavector_insar1;
Wd_insar1   = K_\datavector_insar1;
WG_insar1   = K_\greens_insar1;

%insar2
% data_cov_insar2 = eye(length(datavector_insar2));
data_cov_insar2 = InSARdata2_cov.cov_matrix_T048;

K           = chol(data_cov_insar2,'lower');
K_          = data_sigma2*K;
% W           = inv(K_);
Wd_insar2   = K_\datavector_insar2;
WG_insar2   = K_\greens_insar2;

%insar3
% data_cov_insar3 = eye(length(datavector_insar3));
data_cov_insar3 = InSARdata3_cov.cov_matrix_T157;
K           = chol(data_cov_insar3,'lower');
K_          = data_sigma3*K;
% W           = inv(K_);
Wd_insar3   = K_\datavector_insar3;
WG_insar3   = K_\greens_insar3;




% 
% dcom = [Wd_insar1;Wd_insar2;Wd_insar3;Wd_gps;zeros_mat];
% Gcom = [WG_insar1;WG_insar2;WG_insar3;WG_gps;WL];

dcom= textread('d_com.txt');
Gcom = textread('G_com.txt');



options = optimoptions('lsqlin','display','off','Algorithm','interior-point');

% [slipvec,resnorm,residual] = lsqlin(Gcom ,dcom ,[],[],[],[],[],[],[],options);
slipvec = textread('m_solution.txt');
%slipvec = pinv(tikhA)* Amat'* Bmat; 
greens = [greens_gps;greens_insar1;greens_insar2;greens_insar3];
datavector = [datavector_gps;datavector_insar1;datavector_insar2;datavector_insar3];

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