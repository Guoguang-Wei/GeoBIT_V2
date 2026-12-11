'''
Python3 script, initiated by Guoguang Wei, 09/01/2024

Using InSAR data, GNSS data and Leveling data to build the posterior function for a source with non-planar fault geometry

Default: the coordinate system is UTM

'''

#python3 script
import os
import numpy as np
from posteriors import posterior_a_nonplanar_source_sd_i

import pdb


# from project import init


########--------------------set project---------------------########

home=os.getcwd()# the path that we are running
Mw_prior = 7.9     # a moment magnitude prior
epi_coord  = (28.231,84.731) #[latitude,longitude]
maxdep   = 25      # the depth of bottom edge of the fault
disct_z  = 10      # how many patches along the down-dip direction
rake = 90          # main rake angle(degree), 90 = thrust
segment_coord = 'surfacetrace_for_inversion.txt' #surface traces of fault, which determines how many patches along strike

# project_name='2013_Lushan_source_inversion' #set it!
# run_name='single_rectangular_source'        #set it!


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

########---------design the posterior function  for source parameters  of a rectangular plane----########
#parameter orders: X[km] Y[km] Depth[km] Strike[degree] Dip(degree) Width[km] Length[km] Rake[degree Slip[m] Sigma1 Sigma2 ... 
# define the posterior function that will be called in MPI parallel computing
def post (x):
    return posterior_a_nonplanar_source_sd_i(x,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file,segment_coord,maxdep,disct_z,rake,epi_coord)



# get current script name
# script_path = os.path.abspath(__file__)
# script_name = os.path.basename(script_path)
#print('name of this script:',script_name)

# if not os.path.exists(python_path+'post_fun.py'):
#     #then we copy this script to python path
#     cmd = 'cp ' + script_name + ' ' +  python_path  +'post_fun.py'
#     #print('copy script to desired path:',cmd)
#     os.system(cmd)

########---------------------------------end of code------------------------------########