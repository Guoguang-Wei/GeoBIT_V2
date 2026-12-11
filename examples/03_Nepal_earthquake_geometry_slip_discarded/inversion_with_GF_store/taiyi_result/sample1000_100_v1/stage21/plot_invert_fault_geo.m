clear
addpath /Users/weiguoguang/Desktop/bayesian_inversion/matlab_colormaps-master




%***********read sampling result******** 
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

model_geo = map_est(1:4);
% model_geo = median(allsamples(:,1:4));


%*******prepara surface traces********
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

disct_z =10;
maxdep  = 25;
% make the surface traces 
surftrace_master = [X_surf_km Y_surf_km -ones(numel(X_surf_km),1)*0];
% model_geo= [0 -300 0 0]; 
[p,q,r,trired,ang,xfault,yfault,zfault] = makemesh_masterfault(maxdep,model_geo,surftrace_master,disct_z);

% figure
% trimesh(trired,p,q,r);
% axis equal

%how many patches along strike
num_strike = 20;
%how many patches along dip
num_dip    = 10;
slipvec = textread('m_solution.txt');
slip_para = slipvec(1:num_strike*num_dip*2);
slip_perp = slipvec(num_strike*num_dip*2+1:num_strike*num_dip*4);
allslip = sqrt(slip_para.^2+slip_perp.^2);





%*******plot 3D geometry and select profiles********
ax1 = figure; 

plot(X_surf_km,Y_surf_km ,'-k','linewidth',2);
% patch(p(trired)',q(trired)',r(trired)',repmat(allslip,3,1))
patch(p(trired)',q(trired)',r(trired)',repmat(allslip',3,1),'FaceColor','interp',...
      'EdgeColor',[0.5 0.5 0.5],'FaceAlpha',1)
cm = acc_colormap('bc_fire');
write_cpt_from_cm(cm, 'bc_fire.cpt', [0, 1]);
% cm(1:30,:)=1;
colormap(cm)

% clb = colorbar; 
clb = colorbar('southoutside');
set(clb, 'Position', [0.65 0.31 0.15 0.03]);
ylabel(clb,'Slip[m]');
% colorbar('Position', [0.85 0.15 0.03 0.7]); % [左 下 宽 高]

% caxis([0 5])

% h = ylabel(clb,'Slip(m)','Rotation', 270);
% set(h, 'VerticalAlignment', 'bottom');
% set(h, 'HorizontalAlignment', 'center');
% plot intersected plane
% first plot intersected 
hold on
plot3(xfault(:,7),yfault(:,7),zfault(:,7),'--g','linewidth',2);
hold on
plot3(xfault(:,10),yfault(:,10),zfault(:,10),'--g','linewidth',2);
hold on 
plot3(xfault(:,13),yfault(:,13),zfault(:,13),'--g','linewidth',2);
% hold on
% plot3(xfault(:,7),yfault(:,7),zfault(:,7),'--g','linewidth',2);
% hold on
% plot3(xfault(:,8),yfault(:,8),zfault(:,8),'--g','linewidth',2);

%plot plane1 
x1 = xfault(end,7);x2 = xfault(1,7);y1 = yfault(end,7);y2 = yfault(1,7); z1 = -25; z2 = 0;
fill3([x1,x2,x2,x1],[y1,y2,y2,y1],[z1,z1,z2,z2],'w','FaceAlpha',.7);

%plot plane2
x1 = xfault(end,10);x2 = xfault(1,10);y1 = yfault(end,10);y2 = yfault(1,10); z1 = -25; z2 = 0;
fill3([x1,x2,x2,x1],[y1,y2,y2,y1],[z1,z1,z2,z2],'w','FaceAlpha',.7);

%plot plane3
hold on
x1 = xfault(end,13);x2 = xfault(1,13);y1 = yfault(end,13);y2 = yfault(1,13); z1 = -25; z2 = 0;
fill3([x1,x2,x2,x1],[y1,y2,y2,y1],[z1,z1,z2,z2],'w','FaceAlpha',.7);

% %plot plane3
% hold on 
% x1 = xfault(end,7);x2 = xfault(1,7);y1 = yfault(end,7);y2 = yfault(1,7); z1 = -8; z2 = 0;
% fill3([x1,x2,x2,x1],[y1,y2,y2,y1],[z1,z1,z2,z2],'w','FaceAlpha',.7);
% 
% %plot plane4
% hold on
% x1 = xfault(end,8);x2 = xfault(1,8);y1 = yfault(end,8);y2 = yfault(1,8); z1 = -8; z2 = 0;
% fill3([x1,x2,x2,x1],[y1,y2,y2,y1],[z1,z1,z2,z2],'w','FaceAlpha',.7);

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

% hold on
% % a = quiver3(Xloc(1:step:end),Yloc(1:step:end),Zloc(1:step:end),...
% %     sliparrow((1:step:end),1),sliparrow((1:step:end),2),sliparrow((1:step:end),3)+0.1,'Color','r','linewidth',1);%z+0.1 for showing better
% a = quiver3(Xloc(valid_step_indices), Yloc(valid_step_indices), Zloc(valid_step_indices), ...
%     sliparrow(valid_step_indices, 1), sliparrow(valid_step_indices, 2), sliparrow(valid_step_indices, 3)+0.1, ...
%     'Color', 'r', 'linewidth', 0.5); % z+0.1 for showing better
% 
% set(a,'Maxheadsize',0.2)
% set(a,'AutoScale','on', 'AutoScaleFactor', 0.5)

% a.ShowArrowHead = 'off';
% a.Marker = '.';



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
exportgraphics(gcf, 'invert_geo_20_10.pdf', ...
    'ContentType', 'vector', ...      % 矢量格式
    'Resolution', 600, ...           % 600 DPI
    'BackgroundColor', 'none');      % 透明背景，无白边

% print('invert_geo_8_6_1000_100000.pdf', '-dpdf', '-r600', '-fillpage');

savefig(ax1,'invert_geo');
close(ax1)

%*************plot ending************







%---plot the comprison of inverted fault  at three profiles---

% %compute std for d1 and d2
% d1 = median(allsamples(:,1));
% d2 = median(allsamples(:,2));
% s1 = median(allsamples(:,3));
% s2 = median(allsamples(:,4));
% 
% 
% std_d1 = std(allsamples(:,1),0,1);
% std_d2 = std(allsamples(:,2),0,1);
% std_s1 = std(allsamples(:,3),0,1);
% std_s2 = std(allsamples(:,4),0,1);
% %95% variance
% v_d1 = 1*std_d1;
% v_d2 = 1*std_d2;
% v_s1 = 1*std_s1;
% v_s2 = 1*std_s2;
% 
% %lower bound 
% d1_l = d1 + v_d1;
% d2_l = d2 - v_d2;
% s1_l = s1 - v_s1;
% s2_l = s2 - v_s2;
% %upper bound
% d1_u = d1 - v_d1;
% d2_u = d2 + v_d2;
% s1_u = s1 + v_s1;
% s2_u = s2 + v_s2;


%不再采用STD标准差，采用4分位数

d1 = map_est(1);
d2 = map_est(2);
s1 = map_est(3);
s2 = map_est(4);
% 

d1_samples=allsamples(:,1);
d2_samples=allsamples(:,2);
s1_samples=allsamples(:,3);
s2_samples=allsamples(:,4);

d1_q1_1 = quantile(d1_samples, 0.25);
d1_q3_1 = quantile(d1_samples, 0.75);

d2_q1_1 = quantile(d2_samples, 0.25);
d2_q3_1 = quantile(d2_samples, 0.75);

s1_q1_1 = quantile(s1_samples, 0.25);
s1_q3_1 = quantile(s1_samples, 0.75);

s2_q1_1 = quantile(s2_samples, 0.25);
s2_q3_1 = quantile(s2_samples, 0.75);


%lower bound 
d1_l = d1_q3_1;
d2_l = d2_q1_1;
s1_l = s1_q3_1;
s2_l = s2_q1_1;
%upper bound
d1_u = d1_q1_1;
d2_u = d2_q3_1;
s1_u = s1_q1_1;
s2_u = s2_q3_1;



%plot lower bound geometry
low_geo = [d1_l d2_l s1_l s2_l];
[p_l,q_l,r_l,trired_l,ang_l,xfault_l,yfault_l,zfault_l] =...
    makemesh_masterfault(maxdep,low_geo,surftrace_master,disct_z);

%plot upper bound geometry
up_geo = [d1_u d2_u s1_u s2_u];
[p_u,q_u,r_u,trired_u,ang_u,xfault_u,yfault_u,zfault_u] =...
    makemesh_masterfault(maxdep,up_geo,surftrace_master,disct_z);



ax = figure;
%-------profile A, calculate distance along profile----
% inverted geo
index_A = 12;
depth_A = zfault(:,index_A );
distance_A = depth_A;
distance_A(1) = 0;
for i = 2:11
    distance_A(i) = sqrt((xfault(i,index_A )-xfault(1,index_A ))^2+(yfault(i,index_A )-yfault(1,index_A ))^2);
end
% inverted geo lower bound
depth_A_l = zfault_l(:,index_A );
distance_A_l = depth_A;
distance_L(1) = 0;
for i = 2:11
    distance_A_l(i) = sqrt((xfault_l(i,index_A )-xfault_l(1,index_A ))^2+(yfault_l(i,index_A )-yfault_l(1,index_A ))^2);
end

% inverted geo uppper bound
depth_A_u = zfault_u(:,index_A );
distance_A_u = depth_A;
distance_A_u(1) = 0;
for i = 2:11
    distance_A_u(i) = sqrt((xfault_u(i,index_A )-xfault_u(1,index_A ))^2+(yfault_u(i,index_A )-yfault_u(1,index_A ))^2);
end



%----profile B, calculate distance along profile----
% inverted geo
index_B = 7;
depth_B = zfault(:,index_B);
distance_B = depth_B;
distance_B(1) = 0;
for i = 2:11
    distance_B(i) = sqrt((xfault(i,index_B)-xfault(1,index_B))^2+(yfault(i,index_B)-yfault(1,index_B))^2);
end
% inverted geo lower bound
depth_B_l = zfault_l(:,index_B);
distance_B_l = depth_B;
distance_B_l(1) = 0;
for i = 2:11
    distance_B_l(i) = sqrt((xfault_l(i,index_B)-xfault_l(1,index_B))^2+(yfault_l(i,index_B)-yfault_l(1,index_B))^2);
end

% inverted geo uppper bound
depth_B_u = zfault_u(:,index_B);
distance_B_u = depth_B;
distance_B_u(1) = 0;
for i = 2:11
    distance_B_u(i) = sqrt((xfault_u(i,index_B)-xfault_u(1,index_B))^2+(yfault_u(i,index_B)-yfault_u(1,index_B))^2);
end

%----profile C, calculate distance along profile----
% inverted geo
index_C = 5;
depth_C = zfault(:,index_C);
distance_C= depth_C;
distance_C(1) = 0;
for i = 2:11
    distance_C(i) = sqrt((xfault(i,index_C)-xfault(1,index_C))^2+(yfault(i,index_C)-yfault(1,index_C))^2);
end
% inverted geo lower bound
depth_C_l = zfault_l(:,index_C);
distance_C_l = depth_C;
distance_C_l(1) = 0;
for i = 2:11
    distance_C_l(i) = sqrt((xfault_l(i,index_C)-xfault_l(1,index_C))^2+(yfault_l(i,index_C)-yfault_l(1,index_C))^2);
end

% inverted geo uppper bound
depth_C_u = zfault_u(:,index_C);
distance_C_u = depth_C;
distance_C_u(1) = 0;
for i = 2:11
    distance_C_u(i) = sqrt((xfault_u(i,index_C)-xfault_u(1,index_C))^2+(yfault_u(i,index_C)- yfault_u(1,index_C))^2);
end


h1=plot(distance_A,depth_A,'-r','linewidth',3);
hold on 
plot(distance_A_l,depth_A_l,'-.r','linewidth',1);
hold on 
plot(distance_A_u,depth_A_u,'-.r','linewidth',1);


h2=plot(distance_B,depth_B,'-g','linewidth',3);
hold on 
plot(distance_B_l,depth_B_l,'--g','linewidth',1);
hold on 
plot(distance_B_u,depth_B_u,'--g','linewidth',1);



% hold on
h3 = plot(distance_C,depth_C,'-b','linewidth',3);
hold on
plot(distance_C_u,depth_C_u,'--b','linewidth',1);
hold on
plot(distance_C_l,depth_C_l,'--b','linewidth',1);


% axis equal
% xlabel('Distance along profile [km)');
% ylabel('Depth (km)');
% axis([0 inf -25 0]);


axis([0 155 -25 0]);
% axis equal
xlabel('Distance along profile [km]');
ylabel('Depth[km]');
legend([h1 h2 h3],'Profile A','Profile B','Profile C');

savefig(ax,'comprison_geometry');
% close(ax)



%-----plot dip angles at profiles A and B----------------
[dip_A, depth_A] = calculateDipDepthVectorized(xfault, yfault, zfault,12);
[dip_B, depth_B] = calculateDipDepthVectorized(xfault, yfault, zfault,7);
[dip_C, depth_C] = calculateDipDepthVectorized(xfault, yfault, zfault,5);

% 设置图形大小（15cm宽度，高度自动调整）
ax = figure;
% s1 = scatter(abs(depth_A),dip_A, 40,'r', 'filled', 'Marker', 'o');
% hold on
% s2 = scatter(abs(depth_B),dip_B, 40,'g', 'filled', 'Marker', 's');
% hold on
% s3 = scatter(abs(depth_C),dip_C, 40,'b', 'filled', 'Marker', 'd');

s1 = scatter(dip_A, depth_A,40,'r', 'filled', 'Marker', 'o');
hold on
s2 = scatter(dip_B, depth_B,40,'g', 'filled', 'Marker', 's');
hold on
s3 = scatter(dip_C, depth_C,40,'b', 'filled', 'Marker', 'd');

% 设置图形属性
box on;
grid on;
legend([s1 s2 s3],'Profile A','Profile B','Profile C');
% axis([20 40 -25 0]);
xlabel('Dip angle [°]');
ylabel('Depth [km]');



%-----plot strike angles along profile (row 7)----------------
row = 7;   % 提取第7行
[strikes, dist, changes] = calculateStrikeChangeWithDist(xfault, yfault, row);

% Nature-inspired colors
lineColor = [0.3010, 0.7450, 0.9330];   % 青蓝色 (线)
markerColor = [0.8500, 0.3250, 0.0980]; % 橙红色 (散点)

figure;
% 先画连线（无标记）
plot(dist, strikes, '-', 'Color', lineColor, 'LineWidth', 1.8);
hold on;
% 再叠加散点（带黑色细边框）
scatter(dist, strikes, 55, markerColor, 'filled', ...
    'MarkerEdgeColor', 'k', 'LineWidth', 0.6);

% ----- 添加竖直线条 -----
% 定义要画竖线的点对索引 (第4-5, 第6-7, 第11-12)
pairs = [4,5; 6,7; 11,12];
colors = {'b', 'g', 'r'};   % 蓝、绿、红

% 获取纵轴范围 (数据范围 + 5% 边距)
yMin = min(strikes);
yMax = max(strikes);
yMargin = 0.05 * (yMax - yMin);
yRange = [yMin - yMargin, yMax + yMargin];

for i = 1:size(pairs,1)
    idx1 = pairs(i,1);
    idx2 = pairs(i,2);
    x_center = (dist(idx1) + dist(idx2)) / 2;   % 两散点 x 坐标的中点
    line([x_center, x_center], yRange, 'Color', colors{i}, 'LineWidth', 1.5, 'LineStyle', '-');
end

hold off;

% 左右对调 (x轴反向)
set(gca, 'XDir', 'reverse');

% 设置 x 轴范围完全按照 dist 范围显示（并增加 5% 边距）
xMargin = 0.05 * (max(dist) - min(dist));
xlim([min(dist) - xMargin, max(dist) + xMargin]);

% 图形美化
box on;
grid on;
xlabel('Distance along strike at depth of 17 km [km]');
ylabel('Strike angle [°]');
set(gca, 'FontName', 'Arial', 'FontSize', 12);
set(gcf, 'Color', 'white');



% %---plot patch number demo---
% ax = figure;
% patch(p(trired'),q(trired'),repmat(allslip',3,1),'LineWidth',0.5,...
%     'FaceColor','none',...
%     'EdgeColor',[0 0 0]);
% 
% %plot top edge
% hold on
% plot(xfault(1,:),yfault(1,:),'-k','linewidth',2)
% 
% 
% axis([1 23 1 16])
% 
% offset_x = 1;
% offset_y = -0.5;
% % txt_x = linspace(1+offset_x,22,8);
% txt_x = 1+offset_x:2.75:22+offset_x;
% 
% %txt_y = linspace(1+offset_y,15,6*2);
% txt_y = 16+offset_y:-1.25:1+offset_y+0.5;
% 
% 
% [x_n,y_n] = meshgrid(txt_x,txt_y);
% 
% x = x_n(:);
% y = y_n(:);
% % text(x,y,'1');
% 
% for i = 1:numel(x)
% %     str = string(i);
%     text(x(i),y(i),string(i));
% end
% set(gca,'Xtick',[],'Ytick',[]);
% xlabel('Strike-direction');
% ylabel('Dip-direction');
% savefig(ax,'slip_index_demo');
% close(ax);




















