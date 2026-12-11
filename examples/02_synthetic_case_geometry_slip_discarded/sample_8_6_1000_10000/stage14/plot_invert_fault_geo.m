clear
addpath /Users/weiguoguang/Desktop/bayesian_inversion/matlab_colormaps-master
obs_data_path = '/Users/weiguoguang/Desktop/mine/paper/Bayesian_improved_inversion/Figures_making/plot_syn_fault_data/ori_setting/GNSS_data_syn_50_sites.txt';
GNSSobs = textread(obs_data_path);
%read sampling result 
allsamples = textread('allsamples','','delimiter',',');

model_geo = median(allsamples(:,1:4));

data_sigma    = sqrt(10^(median(allsamples(:,5))));
smooth_factor =  sqrt(10^(median(allsamples(:,6))));



%fault 1 surftrace
x1 = linspace(60, 80, 21);k1 = 0.6;y1 = k1*x1;


%make rupture surface trace with the defined patch numbers 

%how many patches along strike
num_strike = 8;
%how many patches along dip
num_dip    = 6;

[patch_len1,xfault_top1,yfault_top1] = make_surf_trace(x1,y1,num_strike,[]);
%para 1
disct_z =num_dip;
maxdep  = 8;
% make the surface traces 
surftrace_master = [xfault_top1 yfault_top1 -ones(numel(xfault_top1),1)*0];

[p,q,r,trired,ang,xfault,yfault,zfault] = makemesh_masterfault(maxdep,model_geo,surftrace_master,disct_z);

% figure
% trimesh(trired,p,q,r);

%conduct a linear inversion to get slip parameters
subloc  = GNSSobs(:,1:3);
subdisp = GNSSobs(:,4:6);

%rake = 0, so we get strike-slip and dip-slip components,respectively 
rake = 90;

[slipvec,resdata,VR] = lin_inv_for_a_given_geometry(subloc,subdisp,trired,p,q,r,data_sigma,smooth_factor,rake);

slip_para = slipvec(1:num_strike*num_dip*2);
slip_perp = slipvec(num_strike*num_dip*2+1:num_strike*num_dip*4);
allslip = sqrt(slip_para.^2+slip_perp.^2);






ax1 = figure; 

plot(xfault_top1,yfault_top1,'-k','linewidth',2);
% patch(p(trired)',q(trired)',r(trired)',repmat(allslip,3,1))
patch(p(trired)',q(trired)',r(trired)',repmat(allslip',3,1),'FaceColor','interp',...
      'EdgeColor',[0.5 0.5 0.5],'FaceAlpha',1)
cm = acc_colormap('bc_fire');
% cm(1:30,:)=1;
colormap(cm)

% clb = colorbar; 
clb = colorbar('southoutside');
set(clb, 'Position', [0.65 0.31 0.15 0.03]);
ylabel(clb,'Slip[m]');
% colorbar('Position', [0.85 0.15 0.03 0.7]); % [左 下 宽 高]

caxis([0 5])

% h = ylabel(clb,'Slip(m)','Rotation', 270);
% set(h, 'VerticalAlignment', 'bottom');
% set(h, 'HorizontalAlignment', 'center');
% plot intersected plane
% first plot intersected 
hold on
plot3(xfault(:,2),yfault(:,2),zfault(:,2),'--g','linewidth',2);
hold on 
plot3(xfault(:,3),yfault(:,3),zfault(:,3),'--g','linewidth',2);
hold on
plot3(xfault(:,7),yfault(:,7),zfault(:,7),'--g','linewidth',2);
hold on
plot3(xfault(:,8),yfault(:,8),zfault(:,8),'--g','linewidth',2);

%plot plane1 
x1 = xfault(end,2);x2 = xfault(1,2);y1 = yfault(end,2);y2 = yfault(1,2); z1 = -8; z2 = 0;
fill3([x1,x2,x2,x1],[y1,y2,y2,y1],[z1,z1,z2,z2],'w','FaceAlpha',.7);

%plot plane2
hold on
x1 = xfault(end,3);x2 = xfault(1,3);y1 = yfault(end,3);y2 = yfault(1,3); z1 = -8; z2 = 0;
fill3([x1,x2,x2,x1],[y1,y2,y2,y1],[z1,z1,z2,z2],'w','FaceAlpha',.7);

%plot plane3
hold on 
x1 = xfault(end,7);x2 = xfault(1,7);y1 = yfault(end,7);y2 = yfault(1,7); z1 = -8; z2 = 0;
fill3([x1,x2,x2,x1],[y1,y2,y2,y1],[z1,z1,z2,z2],'w','FaceAlpha',.7);

%plot plane4
hold on
x1 = xfault(end,8);x2 = xfault(1,8);y1 = yfault(end,8);y2 = yfault(1,8); z1 = -8; z2 = 0;
fill3([x1,x2,x2,x1],[y1,y2,y2,y1],[z1,z1,z2,z2],'w','FaceAlpha',.7);

xmin = min(xfault(:)) - 0; 
xmax = max(xfault(:)) + 0;
ymin = min(yfault(:)) - 0;
ymax = max(yfault(:)) + 0;
zmin = min(zfault(:)) - 0;
zmax = max(zfault(:)) + 0;
axis ([xmin xmax ymin ymax zmin zmax])
ax = axis; 
plot3([ax(1) ax(2)],[ax(3) ax(3)],[0 0],'k')
plot3([ax(2) ax(2)],[ax(3) ax(4)],[0 0],'k')
plot3([ax(1) ax(1)],[ax(3) ax(4)],[0 0],'k')
plot3([ax(1) ax(2)],[ax(4) ax(4)],[0 0],'k')

patch('XData',[ax(1) ax(2) ax(2) ax(1)],'YData',[ax(3) ax(3) ax(4) ax(4)],'FaceAlpha',0.5,...
    'FaceColor',[0.9 0.9 0.9]);


% axis(ca)
view([4 32])
grid on
box on; 
axis equal
xlabel('X[km]')
ylabel('Y[km]')
zlabel('Depth[km]')
% title('slip distribution')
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
    dipVec(i,:) = cross(normVec,strikeVec(i,:));
   
    dipAng(i) = acosd(dot(normVec,[0 0 1]));
    strAng(i) = acosd(dot(strikeVec(i,:),[0 1 0]));
end

%strike slip
slip1 = slip_perp;
slip2 = slip_para;
% slipVec = [slip1;];
% rake = 0;

sliparrow1 =  slip1.*strikeVec;
% %dip slip
sliparrow2 =  slip2.*dipVec;

sliparrow = sliparrow1 + sliparrow2;

Xloc = mean(xtri')';Yloc = mean(ytri')';Zloc = mean(ztri')';
step = 1;

% 计算每个箭头的长度
arrow_lengths = sqrt(sum(sliparrow.^2, 2));
% 找出长度大于等于0.5的箭头索引
valid_indices = find(arrow_lengths >= 1);

% 使用step参数筛选索引（如果需要）
step_indices = 1:step:length(Xloc);
valid_step_indices = intersect(valid_indices, step_indices);

hold on
% a = quiver3(Xloc(1:step:end),Yloc(1:step:end),Zloc(1:step:end),...
%     sliparrow((1:step:end),1),sliparrow((1:step:end),2),sliparrow((1:step:end),3)+0.1,'Color','r','linewidth',1);%z+0.1 for showing better
a = quiver3(Xloc(valid_step_indices), Yloc(valid_step_indices), Zloc(valid_step_indices), ...
    sliparrow(valid_step_indices, 1), sliparrow(valid_step_indices, 2), sliparrow(valid_step_indices, 3)+0.1, ...
    'Color', 'r', 'linewidth', 0.5); % z+0.1 for showing better

set(a,'Maxheadsize',0.2)
set(a,'AutoScale','on', 'AutoScaleFactor', 0.5)

% a.ShowArrowHead = 'off';
a.Marker = '.';



% 固定宽度
target_width_cm = 10;

% 计算自适应高度
% 获取图形内容边界
ax = gca;
outer_pos = ax.OuterPosition;  % [left bottom width height]

% 基于内容计算高度比例
% 可以根据需要调整这个系数
height_ratio = 1;  % 高度/宽度比例
estimated_height_cm = target_width_cm * height_ratio;



% 设置图形尺寸（单位：厘米）
width = target_width_cm;  % 宽度10cm
height = estimated_height_cm;  % 高度8cm（可根据需要调整）
set(gcf, 'Units', 'centimeters');
set(gcf, 'Position', [10, 10, width, height]);
% 设置图形属性以确保矢量输出
set(gcf, 'Renderer', 'painters');  % 使用矢量渲染器

% 输出为PDF
% 使用exportgraphics函数（最佳解决方案）
exportgraphics(gcf, 'invert_geo_8_6_1000_10000.pdf', ...
    'ContentType', 'vector', ...      % 矢量格式
    'Resolution', 600, ...           % 600 DPI
    'BackgroundColor', 'none');      % 透明背景，无白边

% print('invert_geo_8_6_1000_100000.pdf', '-dpdf', '-r600', '-fillpage');

savefig(ax1,'invert_geo');
close(ax1)


%---plot the comprison of geometry between inverted fault and input
%fault---

%compute std for d1 and d2
d1 = median(allsamples(:,1));
d2 = median(allsamples(:,2));
s1 = median(allsamples(:,3));
s2 = median(allsamples(:,4));


std_d1 = std(allsamples(:,1),0,1);
std_d2 = std(allsamples(:,2),0,1);
std_s1 = std(allsamples(:,3),0,1);
std_s2 = std(allsamples(:,4),0,1);
%95% variance
v_d1 = 1*std_d1;
v_d2 = 1*std_d2;
v_s1 = 1*std_s1;
v_s2 = 1*std_s2;

%lower bound 
d1_l = d1 + v_d1;
d2_l = d2 - v_d2;
s1_l = s1 - v_s1;
s2_l = s2 - v_s2;
%upper bound
d1_u = d1 - v_d1;
d2_u = d2 + v_d2;
s1_u = s1 + v_s1;
s2_u = s2 + v_s2;
%plot lower bound geometry
low_geo = [d1_l d2_l s1_l s2_l];
[p_l,q_l,r_l,trired_l,ang_l,xfault_l,yfault_l,zfault_l] =...
    makemesh_masterfault(maxdep,low_geo,surftrace_master,disct_z);

%plot upper bound geometry
up_geo = [d1_u d2_u s1_u s2_u];
[p_u,q_u,r_u,trired_u,ang_u,xfault_u,yfault_u,zfault_u] =...
    makemesh_masterfault(maxdep,up_geo,surftrace_master,disct_z);


%plot input geometry
input_geo = [1 -80 1 4];
[p_i,q_i,r_i,trired_i,ang_i,xfault_i,yfault_i,zfault_i] =...
    makemesh_masterfault(maxdep,input_geo,surftrace_master,disct_z);
ax = figure;

subplot(141);
%the frist intersected line, calculate distance along profile
% inverted geo
depth = zfault(:,2);
distance = depth;
distance(1) = 0;
for i = 2:7
    distance(i) = sqrt((xfault(i,2)-xfault(1,2))^2+(yfault(i,2)-yfault(1,2))^2);
end
% inverted geo lower bound
depth_l = zfault_l(:,2);
distance_l = depth;
distance_L(1) = 0;
for i = 2:7
    distance_l(i) = sqrt((xfault_l(i,2)-xfault_l(1,2))^2+(yfault_l(i,2)-yfault_l(1,2))^2);
end

% inverted geo uppper bound
depth_u = zfault_u(:,2);
distance_u = depth_u;
distance_u(1) = 0;
for i = 2:7
    distance_u(i) = sqrt((xfault_u(i,2)-xfault_u(1,2))^2+(yfault_u(i,2)-yfault_u(1,2))^2);
end

% input geo 
depth_i = zfault_i(:,2);
distance_i = depth_i;
distance_i(1) = 0;
for i = 2:7
    distance_i(i) = sqrt((xfault_i(i,2)-xfault_i(1,2))^2+(yfault_i(i,2)-yfault_i(1,2))^2);  
end

plot(distance,depth,'-r','linewidth',2);
hold on 
plot(distance_l,depth_l,'--r','linewidth',1);
hold on 
plot(distance_u,depth_u,'--r','linewidth',1);
hold on
plot(distance_i,depth_i,'-b','linewidth',1);
axis([0 inf -8 0]);
% axis equal
xlabel('Distance along profile (km)');
ylabel('Depth (km)');
% legend('estimated gemetry','input geometry');


subplot(142)
%the second intersected line, calculate distance along profile
% inverted geo
depth = zfault(:,3);
distance = depth;
distance(1) = 0;
for i = 2:7
    distance(i) = sqrt((xfault(i,3)-xfault(1,3))^2+(yfault(i,3)-yfault(1,3))^2);
end
% inverted geo lower bound
depth_l = zfault_l(:,3);
distance_l = depth;
distance_L(1) = 0;
for i = 2:7
    distance_l(i) = sqrt((xfault_l(i,3)-xfault_l(1,3))^2+(yfault_l(i,3)-yfault_l(1,3))^2);
end

% inverted geo uppper bound
depth_u = zfault_u(:,2);
distance_u = depth_u;
distance_u(1) = 0;
for i = 2:7
    distance_u(i) = sqrt((xfault_u(i,3)-xfault_u(1,3))^2+(yfault_u(i,3)-yfault_u(1,3))^2);
end

% input geo 
depth_i = zfault_i(:,3);
distance_i = depth_i;
distance_i(1) = 0;
for i = 2:7
    distance_i(i) = sqrt((xfault_i(i,3)-xfault_i(1,3))^2+(yfault_i(i,3)-yfault_i(1,3))^2);  
end
plot(distance,depth,'-r','linewidth',2);
hold on
plot(distance_u,depth_u,'--r','linewidth',1);
hold on
plot(distance_l,depth_l,'--r','linewidth',1);
hold on
plot(distance_i,depth_i,'-b','linewidth',1);
axis([0 inf -8 0]);
% axis equal
xlabel('Distance along profile (km)');
ylabel('Depth (km)');


%lower bound 
d1_l = d1 + v_d1;
d2_l = d2 - v_d2;
s1_l = s1 - v_s1;
s2_l = s2 + v_s2;
%upper bound
d1_u = d1 - v_d1;
d2_u = d2 + v_d2;
s1_u = s1 + v_s1;
s2_u = s2 + v_s2;
%plot lower bound geometry
low_geo = [d1_l d2_l s1_l s2_l];
[p_l,q_l,r_l,trired_l,ang_l,xfault_l,yfault_l,zfault_l] =...
    makemesh_masterfault(maxdep,low_geo,surftrace_master,disct_z);

%plot upper bound geometry
up_geo = [d1_u d2_u s1_u s2_u];
[p_u,q_u,r_u,trired_u,ang_u,xfault_u,yfault_u,zfault_u] =...
    makemesh_masterfault(maxdep,up_geo,surftrace_master,disct_z);

subplot(143)
%the second intersected line, calculate distance along profile
% inverted geo
depth = zfault(:,7);
distance = depth;
distance(1) = 0;
for i = 2:7
    distance(i) = sqrt((xfault(i,7)-xfault(1,7))^2+(yfault(i,7)-yfault(1,7))^2);
end

% inverted geo lower bound
depth_l = zfault_l(:,7);
distance_l = depth;
distance_L(1) = 0;
for i = 2:7
    distance_l(i) = sqrt((xfault_l(i,7)-xfault_l(1,7))^2+(yfault_l(i,7)-yfault_l(1,7))^2);
end

% inverted geo uppper bound
depth_u = zfault_u(:,2);
distance_u = depth_u;
distance_u(1) = 0;
for i = 2:7
    distance_u(i) = sqrt((xfault_u(i,7)-xfault_u(1,7))^2+(yfault_u(i,7)-yfault_u(1,7))^2);
end

% input geo 
depth_i = zfault_i(:,7);
distance_i = depth_i;
distance_i(1) = 0;
for i = 2:7
    distance_i(i) = sqrt((xfault_i(i,7)-xfault_i(1,7))^2+(yfault_i(i,7)-yfault_i(1,7))^2);  
end
plot(distance,depth,'-r','linewidth',2);
hold on
plot(distance_u,depth_u,'--r','linewidth',1);
hold on
plot(distance_l,depth_l,'--r','linewidth',1);
hold on
plot(distance_i,depth_i,'-b','linewidth',1);
% axis equal
axis([0 inf -8 0]);
xlabel('Distance along profile (km)');
ylabel('Depth (km)');



subplot(144)
%the second intersected line, calculate distance along profile
% inverted geo
depth = zfault(:,8);
distance = depth;
distance(1) = 0;
for i = 2:7
    distance(i) = sqrt((xfault(i,8)-xfault(1,8))^2+(yfault(i,8)-yfault(1,8))^2);
end

% inverted geo lower bound
depth_l = zfault_l(:,8);
distance_l = depth;
distance_L(1) = 0;
for i = 2:7
    distance_l(i) = sqrt((xfault_l(i,8)-xfault_l(1,8))^2+(yfault_l(i,8)-yfault_l(1,8))^2);
end

% inverted geo uppper bound
depth_u = zfault_u(:,2);
distance_u = depth_u;
distance_u(1) = 0;
for i = 2:7
    distance_u(i) = sqrt((xfault_u(i,8)-xfault_u(1,8))^2+(yfault_u(i,8)-yfault_u(1,8))^2);
end



% input geo 
depth_i = zfault_i(:,8);
distance_i = depth_i;
distance_i(1) = 0;
for i = 2:7
    distance_i(i) = sqrt((xfault_i(i,8)-xfault_i(1,8))^2+(yfault_i(i,8)-yfault_i(1,8))^2);
end
p1 = plot(distance,depth,'-r','linewidth',2);
hold on
p2 = plot(distance_l,depth_l,'--r','linewidth',1);
hold on
plot(distance_u,depth_u,'--r','linewidth',1);
hold on
p3 = plot(distance_i,depth_i,'-b','linewidth',1);
axis([0 inf -8 0]);
legend([p1 p2 p3],'Estimate','Std. Deviation','Reference')
% axis equal
xlabel('Distance along profile (km)');
ylabel('Depth (km)');

savefig(ax,'comprison_geometry');
close(ax)
%---plot dip, strike,and location comprison for each patch---

% we frist calculate dip, strike,and location with our estimated geometry
xtri = p(trired);
ytri = q(trired);
ztri = r(trired);

%calculate location of each patch
xtri_m = mean(xtri,2);
ytri_m = mean(ytri,2);
ztri_m = mean(ztri,2);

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
    dipVec(i,:) = cross(normVec,strikeVec(i,:));
   
    dipAng(i) = acosd(dot(normVec,[0 0 1]));
    strAng(i) = acosd(dot(strikeVec(i,:),[0 1 0]));
end

% we then calculate dip, strike,and location with input geometry
xtri_i = p_i(trired_i);
ytri_i = q_i(trired_i);
ztri_i = r_i(trired_i);

%calculate location of each patch
xtri_mi = mean(xtri_i,2);
ytri_mi = mean(ytri_i,2);
ztri_mi = mean(ztri_i,2);

strikeVec_i = zeros(size(xtri_i)); dipVec_i = zeros(size(xtri_i));dipAng_i = zeros(size(xtri_i,1),1);strAng_i =zeros(size(xtri_i,1),1);
for i = 1:size(xtri_i,1)
    x = xtri_i(i,:);
    y = ytri_i(i,:);
    z = ztri_i(i,:);
    normVec                      = cross([x(2);y(2);z(2)]-[x(1);y(1);z(1)], [x(3);y(3);z(3)]-[x(1);y(1);z(1)]);
    normVec                      = normVec./norm(normVec);
    
    eY = [0 1 0]';
    eZ = [0 0 1]';
    strikeVec_i(i,:) = cross(eZ,normVec);

    if norm(strikeVec_i(i,:))==0
        strikeVec_i(i,:) = eY*normVec(3);
    end
    strikeVec_i(i,:) = strikeVec_i(i,:)/norm(strikeVec_i(i,:));
    dipVec_i(i,:) = cross(normVec,strikeVec_i(i,:));
   
    dipAng_i(i) = acosd(dot(normVec,[0 0 1]));
    strAng_i(i) = acosd(dot(strikeVec_i(i,:),[0 1 0]));
end

%calculate distance between estimated geometry and input geometry at same
%path index

location_diff = sqrt((xtri_m-xtri_mi).^2+(ytri_m-ytri_mi).^2+(ztri_m-ztri_mi).^2);


%plot location differeces
ax1 = figure;
% plot(1:96,location_diff)
hist(location_diff,24); 
xlabel('location difference (km)')
ylabel('frequecy')
axis([0 1.5 0 20])
close(ax1)

ax2 = figure;
% plot(1:96,dipAng,'r');
% hold on
% plot(1:96,dipAng_i,'b');
hist(dipAng-dipAng_i,24);
xlabel('dip difference (°)')
ylabel('frequecy')
axis([-1 5 0 12])
close(ax2)

ax3 = figure;
% plot(1:96,strAng,'r');
% hold on
% plot(1:96,strAng_i,'b');
hist(strAng - strAng_i,24); 
xlabel('strike difference (°)')
ylabel('frequecy')
axis([-1 5 0 20])
close(ax3)


%---plot slip distribution---
ax2 = figure;
%make a plane
xf = linspace(1,23,9);
yf = linspace(16,1,7);

[xfault,yfault] = meshgrid(xf,yf);
p = xfault(:); q = yfault(:);
rowp = size(xfault,1); 
colp = size(xfault,2);
numpatch = 2*(rowp-1)*(colp-1);

trired = []; 
for i = 1: colp-1
    for j = 1: rowp-1
        trired = [trired; (i-1)*rowp+j (i-1)*rowp+j+1 i*rowp+j+1];
        trired = [trired; (i-1)*rowp+j i*rowp+j i*rowp+j+1];
    end
end

patch(p(trired'),q(trired'),repmat(allslip',3,1),'LineWidth',0.5,...
    'FaceColor','interp',...
    'EdgeColor',[0.5 0.5 0.5]);
cm = acc_colormap('bc_fire');
colormap(cm)
clb = colorbar; 
ylabel(clb,'Slip (m)');

axis([1 23 1 16])
box on 
set(gca,'Xtick',[],'Ytick',[]);
% set(ax2,'DataAspectRatio',[1 1 1],'PlotBoxAspectRatio',[10.5 4 1],'XTick',...
%     zeros(1,0),'YTick',zeros(1,0));

%calculate strike slip vector and dip slip vector for each triangular dislocations
xtri = p(trired);ytri = q(trired);
strikeVec = zeros(size(xtri)); dipVec = zeros(size(xtri));
strikeVec(:,1) = 1; strikeVec(:,2) = 0;
dipVec(:,1) = 0; dipVec(:,2) = 1;

%strike slip
% slipVec = [slip1;];
% rake = 0;
sliparrow1 =  slip_para.*dipVec;
% %dip slip
sliparrow2 =  -slip_perp.*strikeVec;
sliparrow  =  sliparrow1 + sliparrow2;


xtri = p(trired);ytri = q(trired);
Xloc = mean(xtri')';Yloc = mean(ytri')';

step = 1;
hold on
a = quiver(Xloc(1:step:end),Yloc(1:step:end),...
     sliparrow((1:step:end),1),sliparrow((1:step:end),2),'Color','r','linewidth',1);

set(a,'Maxheadsize',0.05)
set(a,'AutoScale','on', 'AutoScaleFactor', 0.8)
%plot the top of fault plane
hold on
plot(xfault(1,:),yfault(1,:),'k','linewidth',2)

xlabel('Strike-direction');
ylabel('Dip-direction');

savefig(ax2,'slip_distribution');
close(ax2)



%---plot patch number demo---
ax = figure;
patch(p(trired'),q(trired'),repmat(allslip',3,1),'LineWidth',0.5,...
    'FaceColor','none',...
    'EdgeColor',[0 0 0]);

%plot top edge
hold on
plot(xfault(1,:),yfault(1,:),'-k','linewidth',2)


axis([1 23 1 16])

offset_x = 1;
offset_y = -0.5;
% txt_x = linspace(1+offset_x,22,8);
txt_x = 1+offset_x:2.75:22+offset_x;

%txt_y = linspace(1+offset_y,15,6*2);
txt_y = 16+offset_y:-1.25:1+offset_y+0.5;


[x_n,y_n] = meshgrid(txt_x,txt_y);

x = x_n(:);
y = y_n(:);
% text(x,y,'1');

for i = 1:numel(x)
%     str = string(i);
    text(x(i),y(i),string(i));
end
set(gca,'Xtick',[],'Ytick',[]);
xlabel('Strike-direction');
ylabel('Dip-direction');
savefig(ax,'slip_index_demo');
close(ax);

%---plot data fit---
% load /Users/weiguoguang/Desktop/bayesian_inversion/synthetic_case/case3_1/GPS_subsampled1.mat
% load /Users/weiguoguang/Desktop/bayesian_inversion/synthetic_case/case3_1/GPS_subsampled2.mat
load /Users/weiguoguang/Desktop/mine/paper/Bayesian_improved_inversion/Figures_making/plot_syn_fault_data/ori_setting/GPS_subsample.mat

addpath /Users/weiguoguang/Desktop/bayesian_inversion/scripts/

[p,q,r,trired,ang,xfault,yfault,zfault] = makemesh_masterfault(maxdep,model_geo,surftrace_master,disct_z);

% calculate green function
% %data 1
% [greens1,datavector1] = grn_func_GPS(subloc1,subdisp1,trired,p,q,r,90);
% %data 2
% [greens2,datavector2] = grn_func_GPS(subloc2,subdisp2,trired,p,q,r,90);

[greens,datavector] = grn_func_GPS(subloc,subdisp,trired,p,q,r,90);

%predict disp
slipvec = [slip_para;slip_perp];

% pre1 = greens1*slipvec;
% pre2 = greens2*slipvec;

pre = greens*slipvec;


% datavector = [datavector1;datavector2;];

% res1 = datavector1 - pre1;
% res2 = datavector2 - pre2;
res = datavector - pre;

ax3 = figure;
%%plot data set 1
%obs
dispx = subdisp(:,1);
dispy = subdisp(:,2); 
dispz = subdisp(:,3);
%pre
prex = pre(1:50);
prey = pre(51:100);
prez = pre(101:150);


xplot = subloc(:,1);
yplot = subloc(:,2);

text(78,26,'Horizontal: 0.5 m','FontWeight','bold')
hold on
q11 = quiver([xplot(:); 78],[yplot(:); 27],[dispx(:); 0.5]*5,[dispy(:); 0]*5,'k','linewidth',1.5);%画箭头,obs
q11.AutoScale = 'off';
hold on
q12 = quiver([xplot(:);],[yplot(:); ],[prex(:);]*5,[prey(:);]*5,'r');%画箭头,pre
q12.AutoScale = 'off';


% scatter(xplot1(:),yplot1(:),[],dispz1(:),'filled','Marker','square')
scatter(xplot(:),yplot(:),10,'k','filled','Marker','square')
% %%----plot data set 2-----
% % h2 = figure;
% %obs
% dispx2 = subdisp2(:,1);
% dispy2 = subdisp2(:,2); 
% dispz2 = subdisp2(:,3);
% %pre
% prex2 = pre2(1:64);
% prey2 = pre2(65:128);
% prez2 = pre2(129:192);
% xplot2 = subloc2(:,1);
% yplot2 = subloc2(:,2);
% hold on
% q21=quiver([xplot2(:); 78],[yplot2(:); 27],[dispx2(:); 0.5]*5,[dispy2(:); 0]*5,'k','linewidth',1.5);%画箭头
% q21.AutoScale = 'off';
% hold on 
% q22=quiver([xplot2(:);],[yplot2(:);],[prex2(:);]*5,[prey2(:);]*5,'r');%画箭头
% q22.AutoScale = 'off';
% hold on
% scatter(xplot2(:),yplot2(:),10,'k','filled','Marker','^')
% scatter(xplot2(:),yplot2(:),[],dispz2(:),'filled','Marker','^')
% cm = acc_colormap('bc_blueredsat');
% colormap(cm)
% clb = colorbar; 
% caxis([-1.2,1.2]);
% % set(clb,'tickdir','out')  % 朝外
% % set(clb,'YTick',-0.2:0.0:1.2); %色标值范围及显示间隔
% % set(clb,'YTickLabel',{'-0.2','0','1.2'}) %具体刻度赋值
% ylabel(clb,'Vertical (m)','FontWeight','bold')
%plot fault plane projected on surface
hold on
plot(xfault(1,:),yfault(1,:),'-k','linewidth',2)
hold on
plot(xfault(:,1),yfault(:,1),'--k')
hold on 
plot(xfault(:,end),yfault(:,end),'--k')
hold on 
plot(xfault(end,:),yfault(end,:),'--k')
legend([q11 q12],{'Observed','Predicted'});
box on
xlabel('X (km)');
ylabel('Y (km)');
axis equal



savefig(ax3,'horizontal_fit');
close(ax3)


%%%calculate vr
% dispx = [dispx1; dispx2];
% dispy = [dispy1; dispy2];
dispxy = [dispx; dispy];
% 
% dispz = [dispz1; dispz2];
% 
% prex = [prex1; prex2];
% prey = [prey1; prey2];
prexy = [prex; prey];

% prez = [prez1; prez2];

%vr at horizontal directions
vr1 = 1-((dispxy - prexy)'*(dispxy - prexy))/(dispxy'*dispxy)
%vr at vertical directions
vr2 = 1-((dispz - prez)'*(dispz - prez))/(dispxy'*dispxy)


ax4 = figure;
text(78,26,'Vertical: 0.5 m','FontWeight','bold')


hold on
q1 = quiver([xplot1(:); 78],[yplot1(:); 27],[dispz1(:)*0; 0]*5,[dispz1(:); 0.5]*5,'k','linewidth',1.5);%画箭头,obs
q1.AutoScale = 'off';
hold on
q1 = quiver([xplot1(:);],[yplot1(:); ],[prez1(:)*0;]*5,[prez1(:);]*5,'r');%画箭头,pre
q1.AutoScale = 'off';
hold on
% scatter(xplot1(:),yplot1(:),[],dispz1(:),'filled','Marker','square')
scatter(xplot1(:),yplot1(:),10,'k','filled','Marker','square')


hold on
q21 = quiver([xplot2(:); 78],[yplot2(:); 27],[dispz2(:)*0; 0]*5,[dispz2(:); 0.5]*5,'k','linewidth',1.5);%画箭头,obs
q21.AutoScale = 'off';
hold on
q22 = quiver([xplot2(:);],[yplot2(:); ],[prez2(:)*0;]*5,[prez2(:);]*5,'r');%画箭头,pre
q22.AutoScale = 'off';




hold on
% scatter(xplot1(:),yplot1(:),[],dispz1(:),'filled','Marker','square')
scatter(xplot2(:),yplot2(:),10,'k','filled','Marker','square')

%plot fault plane projected on surface
hold on
plot(xfault(1,:),yfault(1,:),'-k','linewidth',2)
hold on
plot(xfault(:,1),yfault(:,1),'--k')
hold on 
plot(xfault(:,end),yfault(:,end),'--k')
hold on 
plot(xfault(end,:),yfault(end,:),'--k')



box on
xlabel('X (km)');
ylabel('Y (km)');
axis equal

h = legend([q21 q22],{'Observed','Predicted'});
savefig(ax4,'vertical_fit');
close(ax4)


%---plot correlation---

% index for plot samples,(geo hyper and slip 25,85)
index = [1 2 3 4 5 6 7 25 85 114 174];

plot_samples = allsamples(:,index);
% kde2plot(plot_samples,12,12)



%plot sigm1,2 and 3
log_sigma1_2=allsamples(:,5);
log_sigma2_2=allsamples(:,6);
log_sigma3_2=allsamples(:,7);

sigma1 = sqrt(10.^log_sigma1_2)*100;%convert into cm
sigma2 = sqrt(10.^log_sigma2_2)*100;%convert into cm
sigma3 = sqrt(10.^log_sigma3_2);

ax4 = figure;
subplot(131)
hist(sigma1,50);
hold on 
p1 = plot([1 1],[0 1000],'-g','linewidth',2);
m1 = median(sigma1);
hold on 
p2 = plot([m1 m1],[0 1000],'--r','linewidth',2);
set(gca,'ytick',[])
xlabel('(cm)');
ylabel('Frequency')
% legend([p1 p2],'reference','estimate')
axis([0 4 0 700]);

subplot(132)
hist(sigma2,50);
hold on 
p1 = plot([2 2],[0 1000],'-g','linewidth',2);
m2 = median(sigma2);
hold on 
p2 = plot([m2 m2],[0 1000],'--r','linewidth',2);
set(gca,'ytick',[])
xlabel('(cm)');
ylabel('Frequency')
legend([p1 p2],'Reference','Estimate')
axis([0 4 0 400]);

subplot(133)
hist(sigma3,50);
% hold on 
% p1 = plot([1 1],[0 1000],'-k','linewidth',2);
m3 = median(sigma3);
hold on 
p2 = plot([m3 m3],[0 1000],'--r','linewidth',2);
set(gca,'ytick',[])
% xlabel('(cm)');
ylabel('frequency')
% legend([p1 p2],'reference','estimate')
axis([0 2 0 400]);



%---plot final sampling result for all slip pathchs

% %plot slip parallel to rake
% ax1 =figure;
% row = 12; col =8;
% for i = 1:row
%     for j = 1:col
%         subplot(row,col,j+(i-1)*col)
%         hist(allsamples(:,i+(j-1)*row+7),100)
%         set(gca,'xtick',[])
%         set(gca,'ytick',[])
%         axis([0 6 0 inf])
%         index = i+(j-1)*row;
%         title(string(index));
% %         text(-1,400,string(index))
%     end
% end
% 
% 
% 
% 
% %plot slip perpendicular to rake
% ax2 =figure;
% row = 12; col =8;
% for i = 1:row
%     for j = 1:col
%         subplot(row,col,j+(i-1)*col)
%         hist(allsamples(:,i+(j-1)*row+103),100)
%         set(gca,'xtick',[])
%         set(gca,'ytick',[])
%         axis([-2 2 0 inf])
%         index = i+(j-1)*row;
%         title(string(index));
% %         text(-1,400,string(index))
%     end
% end
% % saveas(ax1,'marginals_slip_perp.png')

%---plot std for parallel slip components and perpendicular slip
%components,respectively

%compute std
std_slip = std(allsamples(:,8:end),0,1);
std_slip_para = std_slip(1:96);
std_slip_perp = std_slip(97:192);

%make a plane
xf = linspace(1,23,9);
yf = linspace(16,1,7);

[xfault,yfault] = meshgrid(xf,yf);
p = xfault(:); q = yfault(:);
rowp = size(xfault,1); 
colp = size(xfault,2);
numpatch = 2*(rowp-1)*(colp-1);

trired = []; 
for i = 1: colp-1
    for j = 1: rowp-1
        trired = [trired; (i-1)*rowp+j (i-1)*rowp+j+1 i*rowp+j+1];
        trired = [trired; (i-1)*rowp+j i*rowp+j i*rowp+j+1];
    end
end

%calculate strike slip vector and dip slip vector for each triangular dislocations
xtri = p(trired);ytri = q(trired);
strikeVec = zeros(size(xtri)); 
dipVec = zeros(size(xtri));
strikeVec(:,1) = 1; strikeVec(:,2) = 0;
dipVec(:,1) = 0; dipVec(:,2) = 1;

%strike slip
% slipVec = [slip1;];
% rake = 0;
sliparrow1 =  slip_para'.*dipVec;
% %dip slip
sliparrow2 =  -slip_perp'.*strikeVec;

%plot slip parallel
ax1 = figure;
patch(p(trired'),q(trired'),repmat(slip_para,3,1),'LineWidth',0.5,...
    'FaceColor','interp','EdgeColor',[0.5 0.5 0.5]);
cm = acc_colormap('bc_fire');
colormap(cm)
clb = colorbar; 
caxis([0 4.9]);
ylabel(clb,'Slip (m)');

axis([1 23 1 16])
box on 
set(gca,'Xtick',[],'Ytick',[]);

sliparrow = sliparrow1;

Xloc = mean(xtri')';Yloc = mean(ytri')';
step = 1;
hold on
a = quiver(Xloc(1:step:end),Yloc(1:step:end),...
     sliparrow((1:step:end),1),sliparrow((1:step:end),2),'Color','r','linewidth',1);

set(a,'Maxheadsize',0.05)
set(a,'AutoScale','on', 'AutoScaleFactor', 0.8)

xlabel('Strike-direction');
ylabel('Dip-direction');

savefig(ax1,'invert_slip_para');
close(ax1)

%plot slip parallel std
ax2 = figure;
patch(p(trired'),q(trired'),repmat(std_slip_para,3,1),'LineWidth',0.5,...
    'FaceColor','interp','EdgeColor',[0.5 0.5 0.5]);
cm = acc_colormap('cmo_deep');
colormap(cm)
clb = colorbar;
caxis([0 0.7]);
ylabel(clb,'Std. (m)');

axis([1 23 1 16])
box on 
set(gca,'Xtick',[],'Ytick',[]);


xlabel('Strike-direction');
ylabel('Dip-direction');

savefig(ax2,'invert_slip_para_std')
close(ax2)


%plot slip perpendicular
ax3 = figure;
patch(p(trired'),q(trired'),repmat(-slip_perp,3,1),'LineWidth',0.5,...
    'FaceColor','interp','EdgeColor',[0.5 0.5 0.5]);
cm = acc_colormap('bc_blueredsat');
colormap(cm)
clb = colorbar; 
caxis([-1.3 1.3]);
ylabel(clb,'Slip (m)');

axis([1 23 1 16])
box on 
set(gca,'Xtick',[],'Ytick',[]);

sliparrow = sliparrow2;

Xloc = mean(xtri')';Yloc = mean(ytri')';
step = 1;
hold on
a = quiver(Xloc(1:step:end),Yloc(1:step:end),...
     sliparrow((1:step:end),1),sliparrow((1:step:end),2),'Color','r','linewidth',1);

set(a,'Maxheadsize',0.05)
set(a,'AutoScale','on', 'AutoScaleFactor', 0.8)

xlabel('Strike-direction');
ylabel('Dip-direction');

savefig(ax3,'invert_slip_perp')
close(ax3)

%plot slip parallel std
ax4 = figure;
patch(p(trired'),q(trired'),repmat(std_slip_perp,3,1),'LineWidth',0.5,...
    'FaceColor','interp','EdgeColor',[0.5 0.5 0.5]);
cm = acc_colormap('cmo_deep');
colormap(cm)
clb = colorbar;
caxis([0 0.9]);
ylabel(clb,'Std. (m)');

axis([1 23 1 16])
box on 
set(gca,'Xtick',[],'Ytick',[]);

xlabel('Strike-direction');
ylabel('Dip-direction');
savefig(ax4,'invert_slip_perp_std');
close(ax4)

% we computer wether slip is gearter than std

diff1 = slip_para - std_slip_para;
slip_para_res = slip_para;
slip_para_res(find(diff1(:)<=0))=0;

diff2 = abs(slip_perp) - std_slip_perp;
slip_perp_res = slip_perp; 
slip_perp_res(find(diff2(:)<=0))=0;

%plot slip parallel with slip > std
%strike slip
% slipVec = [slip1;];
% rake = 0;
sliparrow1 =  slip_para_res'.*dipVec;
% %dip slip
sliparrow2 =  -slip_perp_res'.*strikeVec;


ax5 = figure;
patch(p(trired'),q(trired'),repmat(slip_para_res,3,1),'LineWidth',0.5,...
    'FaceColor','interp','EdgeColor',[0.5 0.5 0.5]);
cm = acc_colormap('bc_fire');
colormap(cm)
clb = colorbar; 
caxis([0 4.9]);
ylabel(clb,'Slip (m)');

axis([1 23 1 16])
box on 
set(gca,'Xtick',[],'Ytick',[]);

sliparrow = sliparrow1;

Xloc = mean(xtri')';Yloc = mean(ytri')';
step = 1;
hold on
a = quiver(Xloc(1:step:end),Yloc(1:step:end),...
     sliparrow((1:step:end),1),sliparrow((1:step:end),2),'Color','r','linewidth',1);

set(a,'Maxheadsize',0.05)
set(a,'AutoScale','on', 'AutoScaleFactor', 0.8)

xlabel('Strike-direction');
ylabel('Dip-direction');

savefig(ax5,'invert_slip_para_res');
close(ax5)


%plot slip perpendicular with slip > std
ax6 = figure;
patch(p(trired'),q(trired'),repmat(-slip_perp_res,3,1),'LineWidth',0.5,...
    'FaceColor','interp','EdgeColor',[0.5 0.5 0.5]);
cm = acc_colormap('bc_blueredsat');
colormap(cm)
clb = colorbar; 
caxis([-1.3 1.3]);
ylabel(clb,'Slip(m)');

axis([1 23 1 16])
box on 
set(gca,'Xtick',[],'Ytick',[]);

sliparrow = sliparrow2;

Xloc = mean(xtri')';Yloc = mean(ytri')';
step = 1;
hold on
a = quiver(Xloc(1:step:end),Yloc(1:step:end),...
     sliparrow((1:step:end),1),sliparrow((1:step:end),2),'Color','r','linewidth',1);

set(a,'Maxheadsize',0.05)
set(a,'AutoScale','on', 'AutoScaleFactor', 0.8)

xlabel('Strike-direction');
ylabel('Dip-direction');

savefig(ax6,'invert_slip_perp_res')
close(ax6)




