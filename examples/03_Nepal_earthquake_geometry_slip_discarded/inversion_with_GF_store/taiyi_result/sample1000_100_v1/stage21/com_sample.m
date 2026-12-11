clear
addpath /Users/weiguoguang/Desktop/bayesian_inversion/scripts/
addpath /Users/weiguoguang/Desktop/bayesian_inversion/matlab_colormaps-master

GNSS_data_path   = '/Users/weiguoguang/Desktop/earthquake/Himalaya_project/data_set/coseismic_geodetic_data/mainshock_20150425/gnss/GNSSdisp_clear.txt';
InSAR_data1_path = '/Users/weiguoguang/Desktop/earthquake/Himalaya_project/data_set/coseismic_geodetic_data/mainshock_20150425/T047/T047_data.txt';
InSAR_data2_path = '/Users/weiguoguang/Desktop/earthquake/Himalaya_project/data_set/coseismic_geodetic_data/mainshock_20150425/T048/T048_data.txt';
InSAR_data3_path = '/Users/weiguoguang/Desktop/earthquake/Himalaya_project/data_set/coseismic_geodetic_data/mainshock_20150425/T157/T157_data.txt';

GNSS_data_cov_path   = '/Users/weiguoguang/Desktop/earthquake/Himalaya_project/data_set/coseismic_geodetic_data/mainshock_20150425/gnss/gnss_cov_matrix.mat';
InSAR_data1_cov_path = '/Users/weiguoguang/Desktop/earthquake/Himalaya_project/data_set/coseismic_geodetic_data/mainshock_20150425/T047/T047_cov_matrix.mat';
InSAR_data2_cov_path = '/Users/weiguoguang/Desktop/earthquake/Himalaya_project/data_set/coseismic_geodetic_data/mainshock_20150425/T048/T048_cov_matrix.mat';
InSAR_data3_cov_path = '/Users/weiguoguang/Desktop/earthquake/Himalaya_project/data_set/coseismic_geodetic_data/mainshock_20150425/T157/T157_cov_matrix.mat';




GNSSdata   = textread(GNSS_data_path);
InSARdata1 = textread(InSAR_data1_path);
InSARdata2 = textread(InSAR_data2_path);
InSARdata3 = textread(InSAR_data3_path);

GNSSdata_cov   = load(GNSS_data_cov_path);
InSARdata1_cov = load(InSAR_data1_cov_path);
InSARdata2_cov = load(InSAR_data2_cov_path);
InSARdata3_cov = load(InSAR_data3_cov_path);


% GNSSobs = textread(obs_data_path);
surface_trace_path = '/Users/weiguoguang/Desktop/GeoBIT_v1/Non_planar_fault_inversion/run_synthetic_case_a_nonplanr_souce_discarding_slip_Nepal_EQ/surfacetrace_for_inversion.txt';
surface_trace_lon_lat = textread(surface_trace_path);


epicenter = [84.731 28.231];% USGS： 28.231°N 84.731°E

%we taKE the epicenter center as the reference origin, convert B L to UTM 
[X_ori,Y_ori,ZONE]=ll2utm(epicenter(2),epicenter(1));
X_ori_km = X_ori/1000; 
Y_ori_km = Y_ori/1000;

%based on the reference origin, we shift coordinate of surface_trace 
[X_surf,Y_surf]=ll2utm(surface_trace_lon_lat (:,2),surface_trace_lon_lat (:,1),ZONE);
X_surf_km = X_surf/1000 - X_ori_km; 
Y_surf_km = Y_surf/1000 - Y_ori_km;


%we need shit coord of GNSS
[X_g,Y_g]=ll2utm(GNSSdata(:,2),GNSSdata(:,1),ZONE);
GNSSdata(:,1) = X_g/1000-X_ori_km;
GNSSdata(:,2) = Y_g/1000-Y_ori_km;
%we need shit coord of InSARdata1
% [X_i1,Y_i1]=ll2utm(InSARdata1(:,2),InSARdata1(:,1),ZONE);
% InSARdata1(:,1) = X_i1/1000-X_ori_km;
% InSARdata1(:,2) = Y_i1/1000-Y_ori_km;
% 
% 
% %we need shit coord of InSARdata2
% [X_i2,Y_i2]=ll2utm(InSARdata2(:,2),InSARdata2(:,1),ZONE);
% InSARdata2(:,1) = X_i2/1000-X_ori_km;
% InSARdata2(:,2) = Y_i2/1000-Y_ori_km;
% 
% %we need shit coord of InSARdata3
% [X_i3,Y_i3]=ll2utm(InSARdata3(:,2),InSARdata3(:,1),ZONE);
% InSARdata3(:,1) = X_i3/1000-X_ori_km;
% InSARdata3(:,2) = Y_i3/1000-Y_ori_km;






% stage = 57;
% beta = 1;
%combine samples for all parameters.
allsamples = textread('allsamples','','delimiter',',');

%%%计算采样的最大后验估计%%%
% ，每列为一个参数的后验样本
nParams = size(allsamples, 2);
map_est = zeros(1, nParams);  % 预分配存储 MAP 估计值

% 并行循环（若需提速且安装了 Parallel Computing Toolbox）
% parfor i = 1:nParams
for i = 1:nParams
    % 核密度估计：
    [f, xi] = ksdensity(allsamples(:, i));
    [~, idx] = max(f);
    map_est(i) = xi(idx);
end






parameter_median = median(allsamples);
parameter_mean = mean(allsamples);

parameter_std = std(allsamples);
model_geo = median(allsamples(:,1:4));

% model_geo = [1 -80 4 1];

data_sigma1    = sqrt(10^(median(allsamples(:,5))));
data_sigma2    = sqrt(10^(median(allsamples(:,6))));
data_sigma3    = sqrt(10^(median(allsamples(:,7))));
data_sigma4    = sqrt(10^(median(allsamples(:,8))));%GPS
% data_sigma4    = 1;
smooth_factor  = sqrt(10^(median(allsamples(:,9))));
% smooth_factor =100;

% sqrt(10^(median(allsamples(:,7))))

% calculate correlation
C = corrcoef(allsamples);
ax = figure;
imagesc(C);
cm = acc_colormap('bc_blueredsat');
% cm_c = cm(30:500,:);


ax = figure; 
for i = 1:9
    subplot(3,3,i)
    hist(allsamples(:,i),50)
end
saveas(ax,'marginals.png')



%make rupture surface trace with the defined patch numbers 

%how many patches along strike
num_strike = 20;
%how many patches along dip
num_dip    = 10;

% [patch_len1,xfault_top1,yfault_top1] = make_surf_trace(surface,y1,num_strike,[]);

%para 1
disct_z =10;
maxdep  = 25;
% make the surface traces 
surftrace_master = [X_surf_km Y_surf_km -ones(numel(X_surf_km),1)*0];
% model_geo= [0 -300 0 0]; 
[p,q,r,trired,ang,xfault,yfault,zfault] = makemesh_masterfault(maxdep,model_geo,surftrace_master,disct_z);

figure
trimesh(trired,p,q,r);
axis equal


%conduct a linear inversion to get slip parameters


%rake = 0, so we get strike-slip and dip-slip components,respectively 
rake = 90;
% 
% [slipvec,resdata,VR] = lin_inv_for_a_given_geometry_multi_data(GNSSdata,InSARdata1,InSARdata2,InSARdata3,GNSSdata_cov,InSARdata1_cov,InSARdata2_cov,InSARdata3_cov,...
%        trired,p,q,r,data_sigma1,data_sigma2,data_sigma3,data_sigma4,smooth_factor,rake);
slipvec = textread('m_solution.txt');

slip_para = slipvec(1:num_strike*num_dip*2);
slip_para(slip_para < 0) = 0;

slip_perp = slipvec(num_strike*num_dip*2+1:num_strike*num_dip*4);
slip_perp(slip_para < 0) = 0;

allslip = sqrt(slip_para.^2+slip_perp.^2);
% allslip(allslip < 2) = 0.1;


% allslip = sqrt(slip_para.^2);
%calcu Mw
[momentmag1] = calc_moment(trired,p,q,r,allslip);

load slipcolor
ax3 = figure; 
patch(p(trired)',q(trired)',r(trired)',repmat(allslip',3,1))
view([28 20])
axis equal 
grid on ; box on 
colorbar 
colormap(slipcolor)
% notetitle = ['stage = ',num2str(stage),';  beta = ',num2str(beta)];
% title(notetitle)
xlabel('mean slip')


% plot arrow
pnew = [p;]; 
qnew = [q;]; 
rnew = [r;];
trirednew = [trired;];



%calculate strike slip vector and dip slip vector for each triangular dislocations
xtri = pnew(trirednew);ytri = qnew(trirednew);ztri = rnew(trirednew);
strikeVec = zeros(size(xtri)); dipVec = zeros(size(xtri));dipAng = zeros(size(xtri,1),1);strAng =zeros(size(xtri,1),1);
for i = 1:size(xtri,1)
    x = xtri(i,:);
    y = ytri(i,:);
    z = ztri(i,:);
    normVec                      = cross([x(2);y(2);z(2)]-[x(1);y(1);z(1)], [x(3);y(3);z(3)]-[x(1);y(1);z(1)]);
    normVec                      = normVec./norm(normVec);
    
    eY = [0 1 0]';
    eZ = [0 0 1]';
    strikeVec(i,:) = cross(eZ,normVec);

    if norm(strikeVec(i,:))==0
        strikeVec(i,:) = eY*normVec(3);
    end
    strikeVec(i,:) = strikeVec(i,:)/norm(strikeVec(i,:));
    % dipVec(i,:) = cross(normVec,strikeVec(i,:));
    dipVec(i,:) = cross(normVec,strikeVec(i,:));
    dipAng(i) = acosd(dot(normVec,[0 0 1]));
    if  dipAng(i)>90
        dipAng(i) = 180 - dipAng(i);
    end
    strAng(i) = acosd(dot(strikeVec(i,:),[0 1 0]));
end

% sliparrow1 =  slip_para.*strikeVec;
sliparrow1 =  slip_para.*(dipVec);
% %dip slip
% sliparrow2 =  slip_perp.*dipVec;
sliparrow2 =  slip_perp.*(-strikeVec);%add minus sign becasue the fault is dipping to the NNE
sliparrow = sliparrow1 + sliparrow2;
% sliparrow = sliparrow1;
hold on
quiver3(mean(xtri')',mean(ytri')',mean(ztri')',sliparrow(:,1),sliparrow(:,2),sliparrow(:,3));

hold on 
% scatter(GNSSdata(:,1),GNSSdata(:,2),10);
% scatter(InSARdata1(:,1),InSARdata1(:,2),10);
scatter(InSARdata2(:,1),InSARdata2(:,2),10);
% scatter(InSARdata3(:,1),InSARdata3(:,2),10);
saveas(ax3,'slipdistmean.png')



%#########output geometry for GMT plot########

X_t = p(trired);  Y_t = q(trired);  Z_t = r(trired);


X_utm = (X_t + X_ori_km)*1000; Y_utm = (Y_t + Y_ori_km)*1000; % km, recover the ture coordinate

LAT = X_utm; LON = Y_utm;% initiate LAT and LON with the same size as X and Y

%
[LAT(:,1), LON(:,1)] = utm2ll(X_utm(:,1),Y_utm(:,1),ZONE);
[LAT(:,2), LON(:,2)] = utm2ll(X_utm(:,2),Y_utm(:,2),ZONE);
[LAT(:,3), LON(:,3)] = utm2ll(X_utm(:,3),Y_utm(:,3),ZONE);

Depth_t              = abs(mean(Z_t,2));%mean depth for a TDE


num_t                = size(trired,1);

% write to a txt file
% output only geometry
fid = fopen('fault_geometry_gmt','wt');
for index = 1:num_t
    fprintf(fid,'%s\n',strcat('> -Z',num2str(Depth_t(index))));
    fprintf(fid,'%f %f\n',LON(index,1),LAT(index,1));
    fprintf(fid,'%f %f\n',LON(index,2),LAT(index,2));
    fprintf(fid,'%f %f\n',LON(index,3),LAT(index,3));
end
fclose(fid);
%output with slip

fid = fopen('fault_geometry_slip_gmt','wt');
for index = 1:num_t
    fprintf(fid,'%s\n',strcat('> -Z',num2str(allslip (index))));
    fprintf(fid,'%f %f \n',LON(index,1),LAT(index,1));
    fprintf(fid,'%f %f \n',LON(index,2),LAT(index,2));
    fprintf(fid,'%f %f\n',LON(index,3),LAT(index,3));
end
fclose(fid);


%output depth contours
depth_5km_XY  = [xfault(3,:)'  yfault(3,:)'];
depth_10km_XY = [xfault(5,:)'  yfault(5,:)'];
depth_15km_XY = [xfault(7,:)'  yfault(7,:)'];
depth_20km_XY = [xfault(9,:)'  yfault(9,:)'];
depth_25km_XY = [xfault(11,:)' yfault(11,:)'];

[LAT_5km,  LON_5km] = utm2ll((depth_5km_XY(:,1)+X_ori_km)*1000,(depth_5km_XY(:,2)+Y_ori_km)*1000,ZONE);
[LAT_10km, LON_10km] = utm2ll((depth_10km_XY(:,1)+X_ori_km)*1000,(depth_10km_XY(:,2)+Y_ori_km)*1000,ZONE);
[LAT_15km, LON_15km] = utm2ll((depth_15km_XY(:,1)+X_ori_km)*1000,(depth_15km_XY(:,2)+Y_ori_km)*1000,ZONE);
[LAT_20km, LON_20km] = utm2ll((depth_20km_XY(:,1)+X_ori_km)*1000,(depth_20km_XY(:,2)+Y_ori_km)*1000,ZONE);
[LAT_25km, LON_25km] = utm2ll((depth_25km_XY(:,1)+X_ori_km)*1000,(depth_25km_XY(:,2)+Y_ori_km)*1000,ZONE);


fid = fopen('depth_5km_contour','wt');
fprintf(fid,'%f %f \n',[LON_5km LAT_5km]');
fclose(fid);

fid = fopen('depth_10km_contour','wt');
fprintf(fid,'%f %f \n',[LON_10km LAT_10km]');
fclose(fid);

fid = fopen('depth_15km_contour','wt');
fprintf(fid,'%f %f \n',[LON_15km LAT_15km]');
fclose(fid);

fid = fopen('depth_20km_contour','wt');
fprintf(fid,'%f %f \n',[LON_20km LAT_20km]');
fclose(fid);

fid = fopen('depth_25km_contour','wt');
fprintf(fid,'%f %f \n',[LON_25km LAT_25km]');
fclose(fid);

%output three profiles 
profile_A_XY = [xfault(:,5)  yfault(:,5)];
profile_B_XY = [xfault(:,7) yfault(:,7)];
profile_C_XY = [xfault(:,12) yfault(:,12)];

[LAT_A,  LON_A] = utm2ll((profile_A_XY(:,1)+X_ori_km)*1000,(profile_A_XY(:,2)+Y_ori_km)*1000,ZONE);
[LAT_B,  LON_B] = utm2ll((profile_B_XY(:,1)+X_ori_km)*1000,(profile_B_XY(:,2)+Y_ori_km)*1000,ZONE);
[LAT_C,  LON_C] = utm2ll((profile_C_XY(:,1)+X_ori_km)*1000,(profile_C_XY(:,2)+Y_ori_km)*1000,ZONE);


fid = fopen('profile_A','wt');
fprintf(fid,'%f %f \n',[LON_A LAT_A]');
fclose(fid);

fid = fopen('profile_B','wt');
fprintf(fid,'%f %f \n',[LON_B LAT_B]');
fclose(fid);

fid = fopen('profile_C','wt');
fprintf(fid,'%f %f \n',[LON_C LAT_C]');
fclose(fid);



%calculate VR for each dataset
%read green's fuctions for each data sets
dcom_ = textread('d_com.txt');
Gcom_ = textread('G_com.txt');


