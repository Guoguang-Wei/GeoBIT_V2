#python 3 script
from SMC_mpi import AMH
import sys
from mpi4py import MPI
import random
import numpy as np
#from post_InSARlos_GPS_maduo_rect_source import post#need set
from post_fun import post#need set
import pdb
import time

# print('ok')
# pdb.set_trace()

resample_matrix = np.load('resmpl.npy')

target = post
#target need be made


covsmpl = np.load('covsmpl.npy')
Neff = np.loadtxt('Neff')
Neff = int(Neff)

beta = np.loadtxt('beta')

LB = np.loadtxt('LB') 
UB = np.loadtxt('UB')


comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()


#total jobs
numjobs = resample_matrix.shape[0]
#print('resample')
#print(resample_matrix.shape)
njob_per_worker = int(numjobs/size)# the number of jobs should be a multiple of the NumProcess[MPI]
job_all_idx =list(range(numjobs))
this_worker_job = [job_all_idx[x] for x in range(rank*njob_per_worker, (rank+1)*njob_per_worker)]

#pdb.set_trace()
#if rank==0:
    # this is head worker
    # jobs are arranged by this worker
    
    #mhsmpl = []#save all result
    #mhpost = []
    
this_smpl = []
this_post = []


for index in this_worker_job:
    start = resample_matrix[index,:]
    #print('test')
    #print(start)
    #t1=time.time()
    G, GP, acc = AMH(start,target,covsmpl,Neff,beta,LB,UB)
    #print("sample taken(s): {}".format(time.time() - t1))
    this_smpl.append(np.transpose(G))
    this_post.append(GP)
   

#print('ok')
# print(this_post)
# pdb.set_trace()
np.savetxt('./tmp/mhsmpl'+str(rank),np.array(this_smpl))
np.savetxt('./tmp/mhpost'+str(rank),np.array(this_post))
    #mhsmpl.append(this_saml)
    #mhpost.append(this_post)
    #data = comm.recv() 
    #for i in range(1,size):
     #mhsmpl.append(data[i][0])
        #mhpost.append(data[i][1])
    #print('ok')
    #print(np.array(mhsmpl))
    #print(np.array(mhpost))
    #np.savetxt('mhsmpl',np.array(mhsmpl))
    #np.savetxt('mhpost',np.array(mhpost))

#else:
#    this_smpl = []
#    this_post = []
#    for index in this_worker_job:
#        start = resample_matrix[index,:]
#        G, GP, acc = AMH(start,target,covsmpl,Neff,beta,LB,UB)
#        this_smpl.append(np.transpose(G))
#        this_post.append(GP)
#    np.savetxt('mhsmpl'+str(rank),np.array(this_smpl))
#    np.savetxt('mhpost'+str(rank),np.array(this_smpl))


