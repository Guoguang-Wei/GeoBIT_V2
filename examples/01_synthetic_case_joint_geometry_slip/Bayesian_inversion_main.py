'''
Python3 script, initiated by Guoguang Wei, 26/03/2025

Call posterior function and start sampling
'''
# invert for non-planar geometry parameters
#python3 script

import os
import sys
import numpy as np
import time
import pdb
from shutil import rmtree

#make the GeoBIT source code importable (src/ at the repository root)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src')))
python_path = sys.path[0]

from pre_posterior import post

#how many datasets do we want to use in inversion
numdataset = 1 # need to set!
numpatch   = 8*6*2

'''
set bound for parameters
'''

#for a non-planar fault with the top edge fixed(Dutta, 2021), the parameter list is as follows:
#D1 D2 S1 S2 rake-parallel-slip rake-perpendicular-slip sigma-data1 sigma-data2 sigma-data3 .... alpha-slip-smoothing

#the number of parameter sigma depends on how many datasets we actully use!

##########################
# geometry parameter boundaries
#########################
D1_min       = -20 # need to set!
D1_max       =  20 # need to set!

D2_min       =  -100 # need to set!
D2_max       =   100 # need to set!

S1_min       =  -10 # need to set!
S1_max       =   10 # need to set!

S2_min       = -10 # need to set!
S2_max       =  10 # need to set!

#lower bound
par_LB = np.array([D1_min, D2_min, S1_min, S2_min])
#upper bound
par_UB = np.array([D1_max, D2_max, S1_max, S2_max])

##########################
# slip parameter boundaries
#########################
#lower and upper bounds for slip component parallel with rake

slip_para_min = 0
slip_para_max = 8

slip_perp_min = -2
slip_perp_max = 2

LBslip_1 = np.ones(numpatch)*slip_para_min
#LBslip_1 = np.ones(numpar)*(-1)
UBslip_1 = np.ones(numpatch)*slip_para_max
#lower and upper bounds for slip component perpendicular with rake
LBslip_2 = np.ones(numpatch)*slip_perp_min
UBslip_2 = np.ones(numpatch)*slip_perp_max

par_LB = np.append(par_LB,LBslip_1)
par_LB = np.append(par_LB,LBslip_2)

par_UB = np.append(par_UB,UBslip_1)
par_UB = np.append(par_UB,UBslip_2)

##########################
# sigma and alpha parameters for data weighting and the strenth of regularization for slip parameters
#########################
sigma_min = -5 #need to set! It is in logarithmic space. The actual sigma = 10**sigma_min
sigma_max =  5 #need to set!

alpha_min = -5 #need to set!
alpha_max =  5 #need to set!

#adding sigma setting which are independent on source parameters
for i in range(numdataset):
    par_LB = np.append(par_LB,sigma_min)
    par_UB = np.append(par_UB,sigma_max)

#finally adding alpha setting
par_LB = np.append(par_LB,alpha_min)
par_UB = np.append(par_UB,alpha_max)
# pdb.set_trace()

'''
test posterior function computing
'''
# 4 geometry parameters + 1 sigma parameters + 1 alpha parameters = 6 parameters
x0 = 1*np.ones(numpatch*2+6)


t1 = time.time()
y = post(x0)
print("sample taken(s): {}".format(time.time() - t1))

t1 = time.time()
y = post(x0)
print(y)
print("sample taken(s): {}".format(time.time() - t1))

# pdb.set_trace()
#end of test


'''
start sample
'''

######set sampling parameters####
sm_save_path = 'sample1'#the path for saving sampling result
num_chains = 10#how many samples we need to characterize parameters. One sample requires a Markov chain
num_steps  = 10 #how many step for a Markov chain
num_cpu    = 1  #how many cpus we want to use. Note num_chains/num_cpu should be integer!



#copy "pre_posterior.py" into the source directory as "post_fun.py". It is
#imported by AHM_mpi.py, the MPI worker spawned by SMC_mpi.py, so that every
#MPI process can access the posterior function.

desired_path_file = python_path+'/post_fun.py'
#delete the original one
if os.path.exists(desired_path_file):
    os.remove(desired_path_file)

#then we copy this script to python path
cmd = 'cp -f ' + 'pre_posterior.py' + ' ' + desired_path_file
print('copy script to desired path:')
print(cmd)
os.system(cmd)


from collections import namedtuple
import matplotlib.pyplot as plt
from  SMC_mpi import SMC_samples
# from  SMC import SMC_samples

pdf = post
NT1 = namedtuple('NT1', 'N Neff target LB UB numcpu sm_save_path')
opt = NT1(num_chains, num_steps, pdf, par_LB, par_UB,num_cpu,sm_save_path)
if not os.path.exists(sm_save_path):
    os.system('mkdir '+ sm_save_path)

NT2 = namedtuple('NT2', 'allsamples postval beta stage covsmpl resmpl')
samples = NT2(None, None, None, None, None, None)

#if we want to start from a broken stage, we need to update NT2
'''
c_p=os.getcwd()
sm_save_path=c_p+'/sample4_ffi/'+'stage24/'
stage = np.array([24])
allsamples  = np.loadtxt(sm_save_path+'allsamples',dtype = float, delimiter=',')
postval     = np.loadtxt(sm_save_path+'postval',   dtype = float, delimiter=',')
postval = postval.reshape(postval.size,1)
beta        = np.loadtxt(sm_save_path+'beta',      dtype = float, delimiter=',')
beta = beta.reshape(beta.size,1) 
#stage       = np.loadtxt(sm_save_path+'stage',      dtype = float, delimiter=',')
covsmpl     = np.loadtxt(sm_save_path+'covsmpl',   dtype = float, delimiter=',')
resmpl      = np.loadtxt(sm_save_path+'resmpl',    dtype = float, delimiter=',')
samples = NT2(allsamples, postval, beta, stage, covsmpl, resmpl)
'''

# run the SMC sampling
#pdb.set_trace()
final = SMC_samples(opt,samples, NT1, NT2)



