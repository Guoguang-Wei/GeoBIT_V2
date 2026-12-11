function write_cpt_from_cm(cm, filename, zrange)
% write_cpt  将 MATLAB colormap 转换为 GMT .cpt 文件
%   cm:        N×3 矩阵，值在 [0,1] 之间
%   filename:  输出的 .cpt 文件名
%   zrange:    可选，[zmin, zmax] 数据范围，默认为 [0,1]
    if nargin < 3
        zrange = [0, 1];
    end
    N = size(cm, 1);
    z = linspace(zrange(1), zrange(2), N);  % 等间距 z 值

    % 将颜色值转换为 0-255 整数（GMT 常用格式）
    cm_int = round(cm * 255);

    fid = fopen(filename, 'w');
    fprintf(fid, '# CPT file generated from MATLAB colormap\n');
    % 背景色 (B) 和前景色 (F) 使用首尾颜色
    fprintf(fid, 'B %d/%d/%d\n', cm_int(1,1), cm_int(1,2), cm_int(1,3));
    % 写入每个颜色段：起始z 起始颜色 结束z 结束颜色
    for i = 1:N-1
        fprintf(fid, '%.6f %d/%d/%d %.6f %d/%d/%d\n', ...
            z(i), cm_int(i,1), cm_int(i,2), cm_int(i,3), ...
            z(i+1), cm_int(i+1,1), cm_int(i+1,2), cm_int(i+1,3));
    end
    fprintf(fid, 'F %d/%d/%d\n', cm_int(end,1), cm_int(end,2), cm_int(end,3));
    fclose(fid);
end