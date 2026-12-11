import os
import sys
#make the GeoBIT source code importable (src/ at the repository root)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src')))

from posteriors import read_surf_segment_with_third_column
from posteriors import convert_to_utm_with_specified_zone_epi,get_InSAR_LOS_data,get_static_GNSS_disp,slipprior_laplac

def forward_and_residuals_nonplanar_source(model, home, data_use, data_cov, Mw_prior,
                                           green_flag, green_store, store_id, nu,
                                           velo_file, segment_coord, maxdep, disct_z,
                                           main_rake, epi_coords):
    '''
    根据模型参数计算正演值、残差和观测数据（顺序一致）。
    
    输入参数与原 posterior 函数完全相同（Mw_prior 保留但此处不使用）。
    
    返回:
        forward_pred   : list of arrays, 每个数据集的正演预测值
        residuals      : list of arrays, 观测 - 正演
        observed_data  : list of arrays, 原始观测数据（与 forward_pred 顺序相同）
        slip           : 1D array, 滑移参数 (strike‑parallel 后接 dip‑parallel)
        G_orig_list    : list of arrays, 原始格林函数矩阵
        d_orig_list    : list of arrays, 原始观测向量（与 observed_data 相同）
    '''
    import numpy as np
    import math
    import utm
    from foward_model import grn_fun_InSAR_tri_cutde, grn_fun_InSAR_tri_store
    from foward_model import grn_fun_GNSS_tri_cutde, grn_fun_GNSS_tri_store
    from foward_model import grn_fun_level_tri_cutde, grn_fun_level_tri_store
    from geometry import makemesh_masterfault
    from scipy.linalg import lstsq  # 或您原来的 solve_least_squares

    # 1. 坐标转换
    epi_easting, epi_northing, zone_num, zone_letter = utm.from_latlon(*epi_coords)

    # 2. 断层几何
    geo_para = model[0:4]
    velo_file_ = None if velo_file is None else home + '/' + velo_file

    surf_trace = read_surf_segment_with_third_column(segment_coord)  # 请确保已定义
    surf_trace_utm = convert_to_utm_with_specified_zone_epi(surf_trace[:, 0:3],
                                                        epi_easting, epi_northing,
                                                        zone_num, zone_letter)
    p, q, r, trired, ang, xfau, yfau, zfau = makemesh_masterfault(maxdep, geo_para,
                                                                   surf_trace_utm, disct_z)

    # 3. 收集所有原始（未加权）的格林函数和数据向量
    G_orig_list = []
    d_orig_list = []

    sigma_index = 4   # 仅用于跳过 sigma 参数，不实际用于加权

    # ---------- InSAR ----------
    if data_use[0] is not None:
        for i in range(len(data_use[0])):
            data_path = home + '/' + str(data_use[0][i])
            InSARdata = get_InSAR_LOS_data(data_path)  # 需定义
            InSARcoord = convert_to_utm_with_specified_zone_epi(InSARdata[:, 0:3],
                                                            epi_easting, epi_northing,
                                                            zone_num, zone_letter)
            InSARvec = InSARdata[:, 3:6]
            InSARlos = InSARdata[:, 6]
            if green_flag == 1:
                grn, datavec = grn_fun_InSAR_tri_cutde(InSARcoord, InSARvec, InSARlos,
                                                       trired, p, q, r, main_rake, 0.25)
            else:
                grn, datavec = grn_fun_InSAR_tri_store(InSARcoord, InSARvec, InSARlos,
                                                       trired, p, q, r, main_rake,
                                                       green_store, store_id, velo_file_)
            grn[np.isnan(grn)] = 0.0
            G_orig_list.append(grn)
            d_orig_list.append(datavec)
            sigma_index += 1   # 跳过对应的 sigma 参数

    # ---------- GNSS ----------
    if data_use[1] is not None:
        for i in range(len(data_use[1])):
            data_path = home + '/' + str(data_use[1][i])
            GNSScoord, GNSSdisp = get_static_GNSS_disp(data_path)  # 需定义
            GNSScoord = convert_to_utm_with_specified_zone_epi(GNSScoord,
                                                           epi_easting, epi_northing,
                                                           zone_num, zone_letter)
            if green_flag == 1:
                grn, datavec = grn_fun_GNSS_tri_cutde(GNSScoord, GNSSdisp,
                                                      trired, p, q, r, main_rake, nu)
            else:
                grn, datavec = grn_fun_GNSS_tri_store(GNSScoord, GNSSdisp,
                                                      trired, p, q, r, main_rake,
                                                      green_store, store_id, velo_file_)
            grn[np.isnan(grn)] = 0.0
            G_orig_list.append(grn)
            d_orig_list.append(datavec)
            sigma_index += 1

    # ---------- Levelling ----------
    if data_use[2] is not None:
        for i in range(len(data_use[2])):
            data_path = home + '/' + str(data_use[2][i])
            Levelcoord, Leveldisp = get_static_level(data_path)  # 需定义
            Levelcoord = convert_to_utm_with_specified_zone_epi(Levelcoord,
                                                            epi_easting, epi_northing,
                                                            zone_num, zone_letter)
            if green_flag == 1:
                grn, datavec = grn_fun_level_tri_cutde(Levelcoord, Leveldisp,
                                                       trired, p, q, r, main_rake, nu)
            else:
                grn, datavec = grn_fun_level_tri_store(Levelcoord, Leveldisp,
                                                       trired, p, q, r, main_rake,
                                                       green_store, store_id, velo_file_)
            grn[np.isnan(grn)] = 0.0
            G_orig_list.append(grn)
            d_orig_list.append(datavec)
            sigma_index += 1

    # 4. 构建加权系统（用于求解滑移，包含拉普拉斯平滑）
    # 重新初始化加权矩阵和向量
    sigma_index = 4
    d_com = np.empty((0, 1))
    G_com = np.empty((0, 0))

    # 辅助函数：处理加权并堆叠
    def add_weighted(grn, datavec, cov_mat, sigma_val):
        nonlocal d_com, G_com
        numdata = len(datavec)
        sigma_s = sigma_val ** 0.5
        if cov_mat is not None:
            K = np.linalg.cholesky(cov_mat)
        else:
            K = np.eye(numdata)
        K_ = sigma_s * K
        W = np.linalg.inv(K_)
        Wd = W @ datavec
        WG = W @ grn
        if d_com.size == 0:
            d_com = Wd.reshape(-1, 1)
            G_com = WG
        else:
            d_com = np.vstack((d_com, Wd.reshape(-1, 1)))
            G_com = np.vstack((G_com, WG))

    # 重新遍历数据集（使用已经存储的原始 G 和 d，避免重复 I/O）
    idx = 0
    # InSAR
    if data_use[0] is not None:
        for i in range(len(data_use[0])):
            grn = G_orig_list[idx]
            dvec = d_orig_list[idx]
            if data_cov[0] is not None:
                cov_path = home + '/' + str(data_cov[0][i])
                cov_mat = np.load(cov_path)
            else:
                cov_mat = None
            sigma_val = 10 ** model[sigma_index]
            add_weighted(grn, dvec, cov_mat, sigma_val)
            sigma_index += 1
            idx += 1

    # GNSS
    if data_use[1] is not None:
        for i in range(len(data_use[1])):
            grn = G_orig_list[idx]
            dvec = d_orig_list[idx]
            if data_cov[1] is not None:
                cov_path = home + '/' + str(data_cov[1][i])
                cov_mat = np.load(cov_path)
            else:
                cov_mat = None
            sigma_val = 10 ** model[sigma_index]
            add_weighted(grn, dvec, cov_mat, sigma_val)
            sigma_index += 1
            idx += 1

    # Levelling
    if data_use[2] is not None:
        for i in range(len(data_use[2])):
            grn = G_orig_list[idx]
            dvec = d_orig_list[idx]
            if data_cov[2] is not None:
                cov_path = home + '/' + str(data_cov[2][i])
                cov_mat = np.load(cov_path)
            else:
                cov_mat = None
            sigma_val = model[sigma_index]   # 注意 levelling 未取 10**，与原函数一致
            add_weighted(grn, dvec, cov_mat, sigma_val)
            sigma_index += 1
            idx += 1

    # 拉普拉斯平滑
    laplac, ltl = slipprior_laplac(trired, p, q, r)  # 需定义
    alpha_index = sigma_index
    alpha = 10 ** model[alpha_index]
    alpha_s = alpha ** 0.5
    WL = (1.0 / alpha_s) * laplac
    G_com = np.vstack((G_com, WL))
    zero_vec = np.zeros((WL.shape[0], 1))
    d_com = np.vstack((d_com, zero_vec))

    # 求解滑移
    m, _, _, _ = lstsq(G_com, d_com, cond=None)  # 或使用 solve_least_squares
    m = m.flatten()

    # 5. 使用原始格林函数计算正演和残差
    forward_pred = []
    residuals = []
    for G_orig, d_orig in zip(G_orig_list, d_orig_list):
        pred = G_orig @ m
        pred = pred.reshape(-1,1)
        res = d_orig - pred
        forward_pred.append(pred)
        residuals.append(res)

    # 观测数据即为 d_orig_list 本身
    observed_data = d_orig_list

    # 计算每个数据集的方差缩减 (Variance Reduction)
    print("\n===== Variance Reduction (VR) for each dataset =====")
    # 确定各类型数据集的数量
    n_insar = len(data_use[0]) if data_use[0] is not None else 0
    n_gnss  = len(data_use[1]) if data_use[1] is not None else 0
    # n_lev   = len(data_use[2]) if data_use[2] is not None else 0

    for idx, (obs, pred) in enumerate(zip(observed_data, forward_pred)):
        obs_flat = obs.flatten()
        pred_flat = pred.flatten()
        ss_res = np.sum((obs_flat - pred_flat) ** 2)
        ss_tot = np.sum(obs_flat ** 2)
        vr = (1 - ss_res / ss_tot) * 100 if ss_tot != 0 else np.nan

        # 构造数据集名称
        if idx < n_insar:
            ds_name = f"InSAR {data_use[0][idx]}"
        elif idx < n_insar + n_gnss:
            gnss_idx = idx - n_insar
            ds_name = f"GNSS {data_use[1][gnss_idx]}"
        else:
            lev_idx = idx - n_insar - n_gnss
            ds_name = f"Levelling {data_use[2][lev_idx]}"

        print(f"{ds_name:40s} VR = {vr:6.2f}%")
    

    return forward_pred, residuals, observed_data, m, G_orig_list, d_orig_list