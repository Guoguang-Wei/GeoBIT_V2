'''
Python3 script, initiated by Guoguang Wei, 26/03/2025

calculate data fit according to the given geometry parameters
'''
# invert for non-planar geometry parameters
#python3 script

import os
import sys
import numpy as np
import time
import pdb
from shutil import rmtree
import subprocess

#make the GeoBIT source code importable (src/ at the repository root)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src')))

from pre_posterior import post
from forward_calc import forward_and_residuals_nonplanar_source

#how many datasets do we want to use in inversion
numdataset = 4 # need to set!


'''
set parameter values
'''
# 4 geometry parameters + 4 sigma parameters + 1 alpha parameters = 9 parameters
x0 = np.zeros(9)#
# inversion without Mw constraint
x0[0] =     2.5597  # D1
x0[1] =   -18.8619  # D2
x0[2] =     2.7912  # S1
x0[3] =    -2.9952  # S2

#sigma for data
x0[4] =  0.5609
x0[5] =  0.0695
x0[6] = -0.0258
# x0[7] =  1.7036
x0[7] =  1.2314
#alpha
x0[8] = -1.7410

# # inversion with Mw constraint
# x0[0] =   3.4675
# x0[1] =  -2.1842
# x0[2] =   2.6907
# x0[3] =  -2.8545
# x0[4] =   0.5154
# x0[5] =   0.0371
# x0[6] =  -0.0620
# x0[7] =   1.1291
# x0[8] =  -1.9053

'''
set project
'''
home=os.getcwd()# the path that we are running
Mw_prior = 7.9     # a moment magnitude prior
epi_coord  = (28.231,84.731) #[latitude,longitude]
maxdep   = 25      # the depth of bottom edge of the fault
disct_z  = 10      # how many patches along the down-dip direction
rake = 90          # main rake angle(degree), 90 = thrust
segment_coord = 'surfacetrace_for_inversion.txt' #surface traces of fault, which determines how many patches along strike

# project_name='2013_Lushan_source_inversion' #set it!
# run_name='single_rectangular_source'        #set it!

'''
set observations
'''
######---------------------set observations--------------------#######
#what types of data that we want to use and give their filenames
#InSAR data    format: column1(x[km])  column2(y[km]) column3(z[km]) column4(east vector)   column5(north vector)  column6(up vector) column7(los disp.[m])
#GNSS  data    format: column1(x[km])  column2(y[km]) column3(z[km]) column4(east disp.[m]) column5(north disp[m]) column6(up [m])
#Leveling data format: column1(x[km])  column2(y[km]) column3(z[km]) column4(up   disp.[m])

#e.g., if no insar data, set it to None
# insar_data = ['T048_data_LON_LAT.txt']
insar_data = ['T047_data_LON_LAT.txt','T048_data_LON_LAT.txt','T157_data_LON_LAT.txt']
# insar_data = None #set it!
gnss_data  = ['GNSSdisp_clear.txt']#set it!
# gnss_data  = None#set it!
level_data = None                 #set it!
insar_data_cov = ['T047_cov_matrix.npy','T048_cov_matrix.npy','T157_cov_matrix.npy']                   #set it!, matrices are in *.npy format, so that we can read fast!
# insar_data_cov = None
gnss_data_cov  = ['gnss_cov_matrix.npy']                #set it!
# gnss_data_cov  = None
level_data_cov = None                      #set it!
data_use = [insar_data,gnss_data,level_data]
data_cov = [insar_data_cov,gnss_data_cov,level_data_cov]

######---------------------set Green's function parameters--------------------#######
# green_flag = 1 # 1:call the cutde package calculating Green's fucnton in an elastic half-space ()
#                # 2:call the GF store in a layered velocity model
nu = 0.25      # this is Poisson's ratio controlling the elasticity

green_flag = 2 # calculate Green's fucnton from a Green's function store built by Pyrocko
#Green's function store shipped with this repository (gf_store/ at the repository root)
green_store = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'gf_store', 'nepal_gf_new'))
store_id    = 'nepal_gf_new'
velo_file   = 'Nepal_velo.txt'
# velo_file   = 'template_velo.txt' #!!!this velocity should be consistent with the velocity model that is used to build the GF store
#this is used to calculate shear modulus at depth and then calulate the moment of each patch, 
#format: Depth(km) p-wave-velocity(km/s) s-wave-velocity(km/s) Qp Qs

'''
calculate forward models
'''
# ================= 2. 调用函数 =================
fwd, res, obs, slip, G_list, d_list = forward_and_residuals_nonplanar_source(
    x0, home, data_use, data_cov, Mw_prior, green_flag,
    green_store, store_id, nu, velo_file, segment_coord,
    maxdep, disct_z, rake, epi_coord
)

# 输出列表顺序：先所有 InSAR，再所有 GNSS
n_insar = len(data_use[0])   # 3
insar_fwd = fwd[:n_insar]    # 每个元素是一维数组 (npts,)
insar_res = res[:n_insar]
insar_obs = obs[:n_insar]

gnss_fwd = fwd[n_insar]      # 第一个 GNSS 数据集的预测（长度 = 3 * n_stations）
gnss_res = res[n_insar]
gnss_obs = obs[n_insar]

# ================= 3. 输出 InSAR 文件 =================
for i, filename in enumerate(data_use[0]):
    # 读取原始文件的经纬度
    orig_path = f"{home}/{filename}"
    coords = np.loadtxt(orig_path, usecols=(0,1))   # 前两列：经度、纬度
    obs_vals = insar_obs[i]      # 一维观测值
    fwd_vals = insar_fwd[i]
    res_vals = insar_res[i]

    # 拼接为 5 列: lon, lat, obs, fwd, res
    out_data = np.column_stack((coords, obs_vals, fwd_vals, res_vals))
    out_name = filename.replace('.txt', '_obs_fwd_res_without_Mw_prior.txt')
    # np.savetxt(out_name, out_data, fmt='%.6f', header='LON LAT OBS FWD RES', comments='')
    np.savetxt(out_name, out_data, fmt='%.6f')
    print(f"Saved: {out_name}")

# ================= 4. 输出 GNSS 文件 =================
gnss_filename = data_use[1][0]
orig_gnss = np.loadtxt(f"{home}/{gnss_filename}")
coords = orig_gnss[:, :3]      # 假设前三列为 lon, lat, height
n_stations = coords.shape[0]

# 观测、预测、残差都是长度为 3*n_stations 的一维数组，需 reshape 为 (n_stations, 3)
obs_gnss = gnss_obs.reshape(n_stations, 3,order='F')   # 列顺序: E, N, U
fwd_gnss = gnss_fwd.reshape(n_stations, 3,order='F')
res_gnss = gnss_res.reshape(n_stations, 3,order='F')

# 拼接为 12 列: lon, lat, height, obsE, obsN, obsU, fwdE, fwdN, fwdU, resE, resN, resU
out_gnss = np.column_stack((coords, obs_gnss, fwd_gnss, res_gnss))
out_name = gnss_filename.replace('.txt', '_obs_fwd_res_without_Mw_prior.txt')
# np.savetxt(out_name, out_gnss, fmt='%.6f',
#            header='LON LAT H OBS_E OBS_N OBS_U FWD_E FWD_N FWD_U RES_E RES_N RES_U',
#            comments='')
np.savetxt(out_name, out_gnss, fmt='%.6f')
print(f"Saved: {out_name}")





