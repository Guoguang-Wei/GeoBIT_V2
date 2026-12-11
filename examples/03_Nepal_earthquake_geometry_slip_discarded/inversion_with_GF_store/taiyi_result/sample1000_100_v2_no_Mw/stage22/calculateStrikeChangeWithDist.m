function [strikes, distances, strike_changes] = calculateStrikeChangeWithDist(xfault_i, yfault_i, rowIndex)
% CALCULATESTRIKECHANGEWITHDIST 计算沿某一行的断层走向及累积距离
%   输入:
%       xfault_i, yfault_i : 二维矩阵，每列为一个断层剖面，每行为相同序号的位置点
%       rowIndex : 指定的行索引（标量整数），提取该行的所有列坐标
%   输出:
%       strikes        : 每个线段的走向（度），以正北为0°顺时针，长度 N-1
%       distances      : 每个线段起点的累积水平距离（与第一个起点的距离），长度 N-1
%                        第一个起点距离为0，后续为各线段起点累积
%       strike_changes : 相邻走向的变化量（度），范围[-180,180]，长度 N-2
%
%   示例:
%       [strikes, dist, changes] = calculateStrikeChangeWithDist(xfault, yfault, 5);

% 输入验证
if nargin < 3
    error('需要三个输入参数：xfault_i, yfault_i, rowIndex');
end
if ~ismatrix(xfault_i) || ~ismatrix(yfault_i)
    error('xfault_i 和 yfault_i 必须是二维矩阵');
end
if size(xfault_i) ~= size(yfault_i)
    error('xfault_i 和 yfault_i 的尺寸必须相同');
end
if rowIndex < 1 || rowIndex > size(xfault_i, 1)
    error('rowIndex 超出矩阵行范围');
end

% 提取指定行的坐标
x_row = xfault_i(rowIndex, :);
y_row = yfault_i(rowIndex, :);
N = length(x_row);

if N < 2
    error('该行的点数不足，至少需要2个点');
end

% 计算相邻点之间的差值和水平距离
dx = diff(x_row);
dy = diff(y_row);
seg_lengths = sqrt(dx.^2 + dy.^2);  % 每个线段的水平长度

% 累积距离：每个线段起点的累积长度（第一个起点距离为0）
cum_dist = [0, cumsum(seg_lengths)];  % 长度 N
% 对于 N-1 个线段，我们通常将走向赋给每个线段的起点，因此距离取 cum_dist(1:end-1)
distances = cum_dist(1:end-1);

% 计算走向（正北为0°，顺时针）
strikes = atan2d(dx, dy);
strikes(strikes < 0) = strikes(strikes < 0) + 360;

% 计算走向变化（相邻走向差，归一化到 [-180,180]）
if N > 2
    delta = diff(strikes);
    delta = mod(delta + 180, 360) - 180;
    strike_changes = delta;
else
    strike_changes = [];
end

end
