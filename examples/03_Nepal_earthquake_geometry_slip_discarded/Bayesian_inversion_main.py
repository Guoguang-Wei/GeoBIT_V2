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
import subprocess

#make the GeoBIT source code importable (src/ at the repository root)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src')))
python_path = sys.path[0]

from pre_posterior import post

#how many datasets do we want to use in inversion
numdataset = 4 # need to set!


'''
set bound for parameters
'''

#for a non-planar fault with the top edge fixed(Dutta, 2021), the parameter list is as follows:
#D1 D2 S1 S2 sigma-data1 sigma-data2 sigma-data3 alpha-slip-smoothing

#the number of parameter sigma depends on how many datasets we actully use!

##########################
# geometry parameter boundaries
#########################
D1_min       = -200 # need to set!
D1_max       =  200 # need to set!

D2_min       =  -500 # need to set!
D2_max       =   0 # need to set!

S1_min       =  -10 # need to set!
S1_max       =   10 # need to set!

S2_min       = -10 # need to set!
S2_max       =  10 # need to set!


#lower bound
par_LB = np.array([D1_min, D2_min, S1_min, S2_min])
#upper bound
par_UB = np.array([D1_max, D2_max, S1_max, S2_max])

##########################
# sigma and alpha parameters for data weighting and the strenth of regularization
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
# 4 geometry parameters + 4 sigma parameters + 1 alpha parameters = 9 parameters
x0 = np.zeros(9)#

# #fault plane1
# x0[0] =  0  # D1
# x0[1] = -300  # D2
# x0[2] = 0 # S1
# x0[3] = 0 # S2

# #sigma for data
# x0[4] = -2.0493
# x0[5] = -0.8380
# x0[6] =  0.2184
# x0[7] = -1.5947
# #alpha
# x0[8] = -2.7560

#by setting optimzed sampled parameter, we can also obtain best slip parameter
# x0[0] =  5.07543630535673  # D1
# x0[1] =  -132.061070947366  # D2
# x0[2] = 0.978597499239374 # S1
# x0[3] = 6.51576502355974 # S2

# #sigma for data
# x0[4] = -2.81996566225069
# x0[5] = -1.21583362763278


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



# inversion with Mw constraint
# x0[0] =   3.4675
# x0[1] =  -2.1842
# x0[2] =   2.6907
# x0[3] =  -2.8545
# x0[4] =   0.5154
# x0[5] =   0.0371
# x0[6] =  -0.0620
# x0[7] =   1.1291
# x0[8] =  -1.9053


# pdb.set_trace()
t1 = time.time()
y = post(x0)
print("sample taken(s): {}".format(time.time() - t1))

t1 = time.time()
y = post(x0)
print(y)
print("sample taken(s): {}".format(time.time() - t1))

pdb.set_trace()
#end of test


'''
start sample
'''

######set sampling parameters####
sm_save_path = 'inversion_with_GF_store/sample1'#the path for saving sampling result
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
# os.system(cmd)
subprocess.run(['cp','-f','pre_posterior.py', desired_path_file])



from collections import namedtuple
import matplotlib.pyplot as plt
from  SMC_mpi import SMC_samples

# from  SMC import SMC_samples

pdf = post
NT1 = namedtuple('NT1', 'N Neff target LB UB numcpu sm_save_path')
opt = NT1(num_chains, num_steps, pdf, par_LB, par_UB,num_cpu,sm_save_path)
if not os.path.exists(sm_save_path):
    subprocess.run(['mkdir', sm_save_path])  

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



