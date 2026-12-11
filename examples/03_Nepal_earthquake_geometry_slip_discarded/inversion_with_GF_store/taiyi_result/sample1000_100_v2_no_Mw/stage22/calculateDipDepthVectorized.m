function [dip_i, depth_i] = calculateDipDepthVectorized(xfault_i, yfault_i, zfault_i, index)
% CALCULATEDIPDEPTHVECTORIZED 向量化计算断层倾角和深度
%
% 使用向量化操作提高计算效率

% 输入验证（同上）

% 提取指定列的数据
xf = xfault_i(:, index);
yf = yfault_i(:, index);
zf = zfault_i(:, index);

% 计算相邻点之间的差值（向量化操作）
dx = diff(xf, 1, 1);  % 沿第1维（行）计算一阶差分
dy = diff(yf, 1, 1);
dz = diff(zf, 1, 1);

% 计算水平距离和垂直距离
dh = sqrt(dx.^2 + dy.^2);
dv = abs(dz);

% 计算倾角（处理除零情况）
dip_i = zeros(size(dh));
dip_i(dh < eps) = 90;  % 垂直断层
valid_idx = dh >= eps;
dip_i(valid_idx) = atand(dv(valid_idx) ./ dh(valid_idx));

% 计算平均深度（相邻两点深度的平均值）
depth_i = (zf(1:end-1, :) + zf(2:end, :)) / 2;
end