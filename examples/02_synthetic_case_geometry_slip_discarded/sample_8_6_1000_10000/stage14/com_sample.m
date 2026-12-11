clear
addpath /Users/weiguoguang/Desktop/bayesian_inversion/scripts/
addpath /Users/weiguoguang/Desktop/bayesian_inversion/matlab_colormaps-master

obs_data_path = '/Users/weiguoguang/Desktop/mine/paper/Bayesian_improved_inversion/Figures_making/plot_syn_fault_data/ori_setting/GNSS_data_syn_50_sites_free.txt';

GNSSobs = textread(obs_data_path);

stage = 57;
beta = 1;
%combine samples for all parameters.
allsamples = textread('allsamples','','delimiter',',');


model_geo = median(allsamples(:,1:4));

% model_geo = [1 -80 4 1];

data_sigma    = sqrt(10^(median(allsamples(:,5))));
smooth_factor = sqrt(10^(median(allsamples(:,6))));


% sqrt(10^(median(allsamples(:,7))))

% calculate correlation
C = corrcoef(allsamples);
ax = figure;
imagesc(C);
cm = acc_colormap('bc_blueredsat');
% cm_c = cm(30:500,:);

% 0   0 255    255 255 255
% 255 255 255  255   0   0
% cm_c = zeros(3,3);
% cm_c(1,:)= [0 0 1];
% cm_c(2,:)= [1 1 1];
% cm_c(3,:)= [1 0 0];
% cm(1:120,:)=1;
%we divide into 8 segment
% %< 0
% segment1 = cm(1:32,:);
% segment2 = cm(33:64,:);
% segment3 = cm(65:96,:);
% segment4 = cm(97:128,:);
% 
% %> 0
% segment5 = cm(129:160,:);
% segment6 = cm(161:192,:);
% segment7 = cm(193:224,:);
% segment8 = cm(225:256,:);
% 
% cm_a = zeros(9,3);
% cm_a(5,:) = 1;
% 
% cm_a(1,:) = segment1(end,:);
% cm_a(2,:) = segment2(end,:);
% cm_a(3,:) = segment3(end,:);
% cm_a(4,:) = segment4(end,:);
% 
% cm_a(6,:) = segment5(end,:);
% cm_a(7,:) = segment6(end,:);
% cm_a(8,:) = segment7(end,:);
% cm_a(9,:) = segment8(end,:);



% cm_c = cm(80:256-80,:);
% colormap(cm_c);
% clb = colorbar; 
% caxis([-1 1])
% ylabel(clb,'Correlation coefficients');
% hold on 
% plot([7 7],[0 199],'-k','linewidth',1)
% hold on
% plot([0 199],[7 7],'-k','linewidth',1)
% 
% hold on
% plot([7+96 7+96],[0 199],'-k','linewidth',1)
% hold on
% plot([0 199],[7+96 7+96],'-k','linewidth',1)
% 
% % set(gca,'ytick',[])
% % set(gca,'xtick',[])
% xlabel('Parameter index')
% ylabel('Parameter index')
% savefig(ax,'correlation_mat');
% 
% %plot allsamples
% axxx = figure; 
% imagesc(allsamples(:,8:end));
% saveas(axxx,'samplesall.png')

%plot postval
postval = textread('postval');
axx = figure; 
hist(postval,50)
saveas(axx,'postval.png')


ax = figure; 
for i = 1:6 
    subplot(3,3,i)
    hist(allsamples(:,i),50)
end
saveas(ax,'marginals.png')




% for i = 8:55
%     subplot(6,8,i-7)
%     hist(allsamples(:,i),100)
%     yticks('');
% %     if mod(i-7,16) ~= 1 
% %         set(gca,'YTickLabel',{' '})
% %     end
% %     if i < 90
% %         set(gca,'XTickLabel',{' '})
% %     end 
% end
% saveas(ax1,'marginals_slip_para.png')

% ax1 =figure;
% row = 12; col =8;
% for i = 1:row
%     for j = 1:col
%         subplot(row,col,j+(i-1)*col)
%         hist(allsamples(:,i+(j-1)*row+103),100)
%     end
% end
% saveas(ax1,'marginals_slip_perp.png')
% 
% 
% meanslip = median(allsamples(:,8:end)); 
% 
% slip_para = meanslip(1:96);
% slip_perp = meanslip(97:192);
% allslip = sqrt(slip_para.^2+slip_perp.^2);

%compute moment


%allslip = slip_perp;
% model_geo = median(allsamples(:,1:4));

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

figure
trimesh(trired,p,q,r);


%conduct a linear inversion to get slip parameters
subloc  = GNSSobs(:,1:3);
subdisp = GNSSobs(:,4:6);

%rake = 0, so we get strike-slip and dip-slip components,respectively 
rake = 90;

[slipvec,resdata,VR] = lin_inv_for_a_given_geometry(subloc,subdisp,trired,p,q,r,data_sigma,smooth_factor,rake);

slip_para = slipvec(1:num_strike*num_dip*2);
slip_perp = slipvec(num_strike*num_dip*2+1:num_strike*num_dip*4);
allslip = sqrt(slip_para.^2+slip_perp.^2);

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
notetitle = ['stage = ',num2str(stage),';  beta = ',num2str(beta)];
title(notetitle)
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
    dipVec(i,:) = cross(normVec,strikeVec(i,:));
   
    dipAng(i) = acosd(dot(normVec,[0 0 1]));
    strAng(i) = acosd(dot(strikeVec(i,:),[0 1 0]));
end

% sliparrow1 =  slip_para.*strikeVec;
sliparrow1 =  slip_para.*dipVec;
% %dip slip
% sliparrow2 =  slip_perp.*dipVec;
sliparrow2 =  -slip_perp.*strikeVec;
sliparrow = sliparrow1 + sliparrow2;
hold on
quiver3(mean(xtri')',mean(ytri')',mean(ztri')',sliparrow(:,1),sliparrow(:,2),sliparrow(:,3));



saveas(ax3,'slipdistmean.png')

