#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Created on 26/11/2023
@author: Guoguang

preparing green function matrices for InSAR Los data, GNSS 3D data, Level data

keep in the mind, we have two approaches of calculating the design matrix of the Green's function for the given data
1. calling cutde code, which will fast calculate the static displacement responding to a triangular patch
2. calling Pyrocko Green's function store, which will fast calculate the static displacement responding to a double couple point source.

The double couple source can be used to approximate either a rectanguar patch or a triangular patch.
"""

###########------------------------InSAR data--------------------------------#######

# Green's function 1
# calcute the design matrix of Green's fuction of InSAR line-of-sight(LOS) data for rectangular patches
# if we call cutde
from ctypes import Structure


def grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,nu):
    '''
    calculate the design matrix of Green's funtion relating InSAR LOS data to the rake-parallel and rake-perpendicular components of rectangular patches
    
    note , green's funcation is based on cutde

    !!!Note, this function can only compute for a given rake
    
    In:
    InSARcoord: X[km] Y[km] Z[km] coordinates of insar data points
    InSARvec:   east, north, up components, which determines how 3-D displacements are projected into the LOS displacement 
    InSARlos:   displacememts[m] along the LOS
    data_cov:   covariance matrix for observations
    trired:     index numbers of vertices of rectangular patches
    p: X[km] coordinate list for vertices
    q: Y[km] coordinate list for vertices
    r: Z[km] coordinate list for vertices
    rake: unit is degree
    nu: Poisson's ratio
    Output:  
    greens:  the design matrix of Green's functin
    datavec: data vector
    '''
    from cutde.halfspace import disp_matrix
    import numpy as np
    from math import pi
    import pdb
    
    numdata = InSARlos.size
    numpatch  = trired.shape[0]#number of rectangulars

    #a rectangular patch is represented by two trigangels
    #1......4
    #.  .   . 
    #.    . .
    #2......3
    trired_column1 = trired[:,0]
    trired_column2 = trired[:,1]
    trired_column3 = trired[:,2]
    trired_column4 = trired[:,3]
    #convert into 2D
    trired_column1 = trired_column1.reshape((numpatch,1))
    trired_column2 = trired_column2.reshape((numpatch,1))
    trired_column3 = trired_column3.reshape((numpatch,1))
    trired_column4 = trired_column4.reshape((numpatch,1))

    #the first  group of triangles is connected with the order of 123
    trired_triangle1 = np.hstack((trired_column1,trired_column2,trired_column3))
    #the second group of triangles is connected with the order of 134
    trired_triangle2 = np.hstack((trired_column1,trired_column3,trired_column4))
    
    fault_xyz = np.array((p.flatten(),q.flatten(),r.flatten())).T
    
    #-----We first calculate the design matrix of Green's function for the first  group of triangles----
    fault_tris1 = np.array(trired_triangle1,dtype = np.int64)
    fault_vertex1 = fault_xyz[fault_tris1]#triangle pars 
    #get disp-tri matrix
    disp_mat1 = disp_matrix(obs_pts = InSARcoord, tris = fault_vertex1, nu=nu)
    #get disp-tri matrix for strike,dip and tensile component
    #column1-strike column2-dip column3-tensile
    Matrix1_slipcom = disp_mat1.reshape((-1, 3))
    # pdb.set_trace()
    # set unit rake-parallel slip
    U1strike   = np.cos(rake*pi/180)
    U1dip      = np.sin(rake*pi/180)
    slip_U1    = np.array([U1strike,U1dip,0])
    #sum three slip components
    Matrix1_s1   = Matrix1_slipcom.dot(slip_U1.flatten())
    #get disp-U1 Matrix
    Matrix1_U1   =  Matrix1_s1.reshape((-1, numpatch)) 
    #range Matrix1_U1, order dispx_vec,dispy_vec,dispz_vec
    Matrix1_dispx1 = Matrix1_U1[0:numdata*3:3,:]
    Matrix1_dispy1 = Matrix1_U1[1:numdata*3:3,:]
    Matrix1_dispz1 = Matrix1_U1[2:numdata*3:3,:]
    #get green fuction for U1, 3-D displacements are projected on LOS
    greens11 = Matrix1_dispx1*InSARvec[:,0].reshape(numdata,1) + Matrix1_dispy1*InSARvec[:,1].reshape(numdata,1) + Matrix1_dispz1*InSARvec[:,2].reshape(numdata,1)

    #set unit rake-perpendicular slip
    rake_ = rake + 90
    U2strike   = np.cos(rake_*pi/180)
    U2dip      = np.sin(rake_*pi/180)
    slip_U2    = np.array([U2strike,U2dip,0])
    #sum three slip components
    Matrix1_s2  = Matrix1_slipcom.dot(slip_U2.flatten())
    #get disp-U2 Matrix
    Matrix1_U2  = Matrix1_s2.reshape((-1, numpatch))
    #range Matrix1_U2, order dispx_vec,dispy_vec,dispz_vec
    Matrix1_dispx2 = Matrix1_U2[0:numdata*3:3,:]
    Matrix1_dispy2 = Matrix1_U2[1:numdata*3:3,:]
    Matrix1_dispz2 = Matrix1_U2[2:numdata*3:3,:]
    #get green fuction for U2, 3-D displacements are projected on LOS 
    greens12 = Matrix1_dispx2*InSARvec[:,0].reshape(numdata,1) + Matrix1_dispy2*InSARvec[:,1].reshape(numdata,1) + Matrix1_dispz2*InSARvec[:,2].reshape(numdata,1)

    #combine the design Green's function matrices
    greens1 = np.hstack((greens11,greens12))
    
    #-----We then calculate the design matrix of Green's function for the second group of triangles----
    fault_tris2 = np.array(trired_triangle2,dtype = np.int64)
    fault_vertex2 = fault_xyz[fault_tris2]#triangle pars 
    #get disp-tri matrix
    disp_mat2 = disp_matrix(obs_pts = InSARcoord, tris = fault_vertex2, nu=nu)
    #get disp-tri matrix for strike,dip and tensile component
    #column1-strike column2-dip column3-tensile
    Matrix2_slipcom = disp_mat2.reshape((-1, 3))
    
    # set unit rake-parallel slip
    U1strike   = np.cos(rake*pi/180)
    U1dip      = np.sin(rake*pi/180)
    slip_U1    = np.array([U1strike,U1dip,0])
    #sum three slip components
    Matrix2_s1   = Matrix2_slipcom.dot(slip_U1.flatten())
    #get disp-U1 Matrix
    Matrix2_U1   =  Matrix2_s1.reshape((-1, numpatch)) 
    #range Matrix1_U1, order dispx_vec,dispy_vec,dispz_vec
    Matrix2_dispx1 = Matrix2_U1[0:numdata*3:3,:]
    Matrix2_dispy1 = Matrix2_U1[1:numdata*3:3,:]
    Matrix2_dispz1 = Matrix2_U1[2:numdata*3:3,:]
    #get green fuction for U1, 3-D displacements are projected on LOS
    greens21 = Matrix2_dispx1*InSARvec[:,0].reshape(numdata,1) + Matrix2_dispy1*InSARvec[:,1].reshape(numdata,1) + Matrix2_dispz1*InSARvec[:,2].reshape(numdata,1)

    #set unit rake-perpendicular slip
    rake_ = rake + 90
    U2strike   = np.cos(rake_*pi/180)
    U2dip      = np.sin(rake_*pi/180)
    slip_U2    = np.array([U2strike,U2dip,0])
    #sum three slip components
    Matrix2_s2  = Matrix2_slipcom.dot(slip_U2.flatten())
    #get disp-U2 Matrix
    Matrix2_U2  = Matrix2_s2.reshape((-1, numpatch))
    #range Matrix1_U2, order dispx_vec,dispy_vec,dispz_vec
    Matrix2_dispx2 = Matrix2_U2[0:numdata*3:3,:]
    Matrix2_dispy2 = Matrix2_U2[1:numdata*3:3,:]
    Matrix2_dispz2 = Matrix2_U2[2:numdata*3:3,:]
    #get green fuction for U2, 3-D displacements are projected on LOS 
    greens22 = Matrix2_dispx2*InSARvec[:,0].reshape(numdata,1) + Matrix2_dispy2*InSARvec[:,1].reshape(numdata,1) + Matrix2_dispz2*InSARvec[:,2].reshape(numdata,1)

    #combine the design Green's function matrices
    greens2 = np.hstack((greens21,greens22))

    #greens1 plus greens2 result in the design Green's function of rectangular patches
    greens =  greens1 + greens2

    datavec = (InSARlos.T).reshape((-1,1))

    return greens,datavec

# Green's function 2
# calcute the design matrix of Green's fuction of InSAR line-of-sight(LOS) data for rectangular patches
# if we are based on the Green's store
def grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,green_store,store_id,velo_file):
    '''
    calculate the design matrix of Green's funtion relating InSAR LOS data to the rake-parallel and rake-perpendicular components of rectangular patches
    note , green's funcation based on a GF store

    In:
    InSARcoord: X[km] Y[km] Z[km] coordinates of insar data points
    InSARvec: east, north, up components 
    InSARlos: displacememts[m] along the los

    trired: index numbers of vertices of triangular patches
    p: X[km] coordinates for vertices
    q: Y[km] coordinates for vertices
    r: Z[km] coordinates for vertices
    rake: fault rake
  
    green_store: the path where the green store is saved
    store_id:    green function store identity
    velo_file:   velocity file

    Out:
    greens:  the design matrix of Green's functin
    datavec: data vector
    '''

    import numpy as np
    from math import pi
    import pdb
    import time
    from pyrocko import gf
    
    #get x, y, z coordinates for each corner of the rectangular patches
    p_corner,q_corner,r_corner = get_vertices_coordinate_rectangle(trired,p,q,r)

    #get coordinate for target InSAR stations
    xcoord = InSARcoord[:,0]
    ycoord = InSARcoord[:,1]
    
    numpatch = trired.shape[0] #number of patches
    numdata = InSARlos.size  #number of data points

    #---start a GF strore engine---
    # The computation is performed by calling process on the engine
    # engine = gf.LocalEngine(store_dirs=['/mnt/hdisk2/gg_wei/GF_store/maduo_gf'])
    # store_id = 'maduo_gf'
    engine = gf.LocalEngine(store_dirs=[green_store])
    store_id = store_id
    #---set target surface field---
    easts = xcoord.flatten()
    norths = ycoord.flatten()
    km = 1e3  # for convenience
    # We initialize the static target
    static_target = gf.StaticTarget(
    north_shifts=norths*km,
    east_shifts=easts*km,
    #interpolation='nearest_neighbor',#or 'multilinear'
    interpolation='multilinear',
    store_id=store_id)
    #---compute green function---
    U_pa = np.zeros((numdata,numpatch))#Green's matrix for the rake-parallel component
    U_pe = np.zeros((numdata,numpatch))#Green's matrix for the rake-perpendicular component

    for i in range(numpatch):
        x_rect = p_corner[i,:]
        y_rect = q_corner[i,:]
        z_rect = r_corner[i,:]
        #pdb.set_trace()
        #t1 = time.time()
        #---calculate basically geometric parameters on each parameter---
        #p1'''''p4
        #'     '
        #'     '
        #p2'''''p3
        #ca
        p1 = np.array([x_rect[0], y_rect[0], z_rect[0]])
        p2 = np.array([x_rect[1], y_rect[1], z_rect[1]])
        p3 = np.array([x_rect[2], y_rect[2], z_rect[2]])

        strike,dip = cal_strike_dip(p1,p2,p3)

        #get center of the rectangular source
        north_shift = np.mean(y_rect)
        east_shift = np.mean(x_rect)
        depth = abs(np.mean(z_rect))
        
        #km to m
        km = 1e3  # for convenience
        #get width by p1-p2
        width = np.sqrt((x_rect[0]-x_rect[1])**2+(y_rect[0]-y_rect[1])**2+(z_rect[0]-z_rect[1])**2)
        #get length by p1-p4
        length = np.sqrt((x_rect[0]-x_rect[3])**2+(y_rect[0]-y_rect[3])**2+(z_rect[0]-z_rect[3])**2)

        
        #get shear modulus (rigidity) at the depth of the patch
        structure = velo_file
        mu=get_mu(structure,depth)
        moment = mu*(width*km)*(length*km)
        Mw = 2*np.log10(moment)/3 - 6.033 #get the moment Mw of this patch for 1m slip

        # pdb.set_trace()
        #--------------------------------------------------------------------
        #---then we get a double couple souce for the rake-parallel component---
        #--------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake, strike=strike,
            magnitude = Mw)

        result = engine.process(dc_source, static_target)
        target = 0
        N = result.request.targets[target].coords5[:, 2]
        E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux =  synth_disp['displacement.e']
        Uy =  synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']

        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)
        #3-D displacements are projected on LOS
        Uf = Uxv*InSARvec[:,0].reshape(numdata,1) + Uyv*InSARvec[:,1].reshape(numdata,1) + Uzv*InSARvec[:,2].reshape(numdata,1)
        U_pa[:,i] = Uf.flatten()

        #-----------------------------------------------------------------------
        #---then we get a double couple source for the rake-perpdicular component---
        #-----------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake + 90, strike=strike,
            magnitude = Mw)

        result = engine.process(dc_source, static_target)
        target = 0
        #N = result.request.targets[target].coords5[:, 2]
        #E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux = synth_disp['displacement.e']
        Uy = synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']

        #Ux,Uy,Uz = cal_syn_disp(xcoord,ycoord,zcoord,xparco,yparco,zparco,rake,1)
        #print("greenfunction time taken(s): {}".format(time.time() - t1))
        #pdb.set_trace()
        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)

        #3-D displacements are projected on LOS
        Uf = Uxv*InSARvec[:,0].reshape(numdata,1) + Uyv*InSARvec[:,1].reshape(numdata,1) + Uzv*InSARvec[:,2].reshape(numdata,1)
        U_pe[:,i] = Uf.flatten()

    greens = np.hstack((U_pa,U_pe))
    datavec = (InSARlos.T).reshape((-1,1))
    #print("greenfunction time taken(s): {}".format(time.time() - t1))
    return greens,datavec
   
# Green's fuction 3
# calcute the design matrix of Green's fuction of InSAR line-of-sight(LOS) data for triangular patches
# if we call cutde
def grn_fun_InSAR_tri_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,nu):    
    '''
    calculate the design matrix of Green's funtion relating InSAR LOS data to the rake-parallel and rake-perpendicular components of triangular patches
    
    note , green's funcation is based on cutde
    
    In:
    InSARcoord: X[km] Y[km] Z[km] coordinates of insar data points
    InSARvec:   east, north, up components, which determines how 3-D displacements are projected into the LOS displacement 
    InSARlos:   displacememts[m] along the LOS
    data_cov:   covariance matrix for observations
    trired:     index numbers of vertices of triangular patches
    p: X[km] coordinate list for vertices
    q: Y[km] coordinate list for vertices
    r: Z[km] coordinate list for vertices
    rake: unit is degree
    nu: Poisson's ratio
    Output:  
    greens:  the design matrix of Green's functin
    datavec: data vector
    '''
    
    from cutde.halfspace import disp_matrix
    import numpy as np
    from math import pi
    import pdb
    
    numdata = InSARlos.size
    numpatch  = trired.shape[0]#number of triangles,we have total of 2*numpars slip parameters

    #pdb.set_trace()
    fault_xyz = np.array((p.flatten(),q.flatten(),r.flatten())).T
    fault_tris = np.array(trired,dtype = np.int64)
    fault_vertex = fault_xyz[fault_tris]#triangle pars 

    #------get disp-tri matrix------
    disp_mat = disp_matrix(obs_pts = InSARcoord, tris = fault_vertex, nu=nu)
    #get disp-tri matrix for strike,dip and tensile component
    #column1-strike column2-dip column3-tensile
    Matrix_slipcom = disp_mat.reshape((-1, 3))


    #------for slip component(U1) parallel with rake vector------
    U1strike   = np.cos(rake*pi/180)
    U1dip      = np.sin(rake*pi/180)
    slip_U1    = np.array([U1strike,U1dip,0])
    #sum three slip components
    Matrix_s1   = Matrix_slipcom.dot(slip_U1.flatten())
    #get disp-U1 Matrix
    Matrix_U1   =  Matrix_s1.reshape((-1, numpatch))
    #range Matrix_U1, order dispx_vec,dispy_vec,dispz_vec
    Matrix_dispx1 = Matrix_U1[0:numdata*3:3,:]
    Matrix_dispy1 = Matrix_U1[1:numdata*3:3,:]
    Matrix_dispz1 = Matrix_U1[2:numdata*3:3,:]
    #get green fuction for U1, 3-D displacements are projected on LOS 
    #pdb.set_trace()
    greens1 = Matrix_dispx1*InSARvec[:,0].reshape(numdata,1) + Matrix_dispy1*InSARvec[:,1].reshape(numdata,1) + Matrix_dispz1*InSARvec[:,2].reshape(numdata,1)
    #greens2 = Matrix_dispx2*InSARvec[:,0].reshape(numdata,1) + Matrix_dispy2*InSARvec[:,1].reshape(numdata,1) + Matrix_dispz2*InSARvec[:,2].reshape(numdata,1)    


    #------for slip component(U2) perpendicular with rake vector------
    #pdb.set_trace()
    rake = rake + 90
    U2strike   = np.cos(rake*pi/180)
    #U2strike=round(U2strike,10)
    U2dip      = np.sin(rake*pi/180)
    slip_U2    = np.array([U2strike,U2dip,0])
    #sum three slip components
    Matrix_s2  = Matrix_slipcom.dot(slip_U2.flatten())
    #get disp-U2 Matrix
    Matrix_U2  = Matrix_s2.reshape((-1, numpatch))
    #range Matrix_U2, order dispx_vec,dispy_vec,dispz_vec
    Matrix_dispx2 = Matrix_U2[0:numdata*3:3,:]
    Matrix_dispy2 = Matrix_U2[1:numdata*3:3,:]
    Matrix_dispz2 = Matrix_U2[2:numdata*3:3,:]

    #get green fuction for U2, 3-D displacements are projected on LOS 
    greens2 = Matrix_dispx2*InSARvec[:,0].reshape(numdata,1) + Matrix_dispy2*InSARvec[:,1].reshape(numdata,1) + Matrix_dispz2*InSARvec[:,2].reshape(numdata,1)

    greens = np.hstack((greens1,greens2))

    datavec = (InSARlos.T).reshape((-1,1))

    return greens,datavec

# Green's fuction 4
# calcute the design matrix of Green's fuction of InSAR line-of-sight(LOS) data for triangular patches
# if we are based on Green's store
def grn_fun_InSAR_tri_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,green_store,store_id,velo_file):
    '''
    calculate the design matrix of Green's funtion relating InSAR LOS data to the rake-parallel and rake-perpendicular components of triangular patches
    note, green's funcation based on a GF store

    In:
    InSARcoord: X[km] Y[km] Z[km] coordinates of insar data points
    InSARvec: east, north, up components 
    InSARlos: displacememts[m] along the los

    trired: index numbers of vertices of triangular patches
    p: X[km] coordinates for vertices
    q: Y[km] coordinates for vertices
    r: Z[km] coordinates for vertices
    rake: fault rake
  
    green_store: the path where the green store is saved
    store_id:    green function store identity
    velo_file:   velocity file

    Out:
    greens:  the design matrix of Green's function
    datavec: data vector
    '''

    import numpy as np
    from math import pi
    import pdb
    import time
    from pyrocko import gf
    #get x, y, z coordinates for each corner of the triangular patches
    p_corner,q_corner,r_corner = get_vertices_coordinate_triangle(trired,p,q,r)

    #get coordinate for target InSAR stations
    xcoord = InSARcoord[:,0]
    ycoord = InSARcoord[:,1]
    
    numpatch = trired.shape[0] #number of patches
    numdata  = InSARlos.size  #number of data point

    #---start a GF strore engine---
    # The computation is performed by calling process on the engine
    # engine = gf.LocalEngine(store_dirs=['/mnt/hdisk2/gg_wei/GF_store/maduo_gf'])
    # store_id = 'maduo_gf'
    engine = gf.LocalEngine(store_dirs=[green_store])
    store_id = store_id
    #---set target surface field---
    easts = xcoord.flatten()
    norths = ycoord.flatten()
    km = 1e3  # for convenience
    # We initialize the static target
    static_target = gf.StaticTarget(
    north_shifts=norths*km,
    east_shifts=easts*km,
    #interpolation='nearest_neighbor',#or 'multilinear'
    interpolation='multilinear',
    store_id=store_id)
    #---compute green function---
    U_pa = np.zeros((numdata,numpatch))#Green's matrix for the rake-parallel component
    U_pe = np.zeros((numdata,numpatch))#Green's matrix for the rake-perpendicular component

    for i in range(numpatch):
        x_rect = p_corner[i,:]
        y_rect = q_corner[i,:]
        z_rect = r_corner[i,:]
        #pdb.set_trace()
        #t1 = time.time()
        #---calculate basically geometric parameters on each parameter---
        #p1
        #' '    
        #'    ' 
        #p2'''''p3
        #or 
        #p1'''''p3
        #'  '   '
        #'    ' '
        #       p2
        #ca

        p1 = np.array([x_rect[0], y_rect[0], z_rect[0]])
        p2 = np.array([x_rect[1], y_rect[1], z_rect[1]])
        p3 = np.array([x_rect[2], y_rect[2], z_rect[2]])

        strike,dip = cal_strike_dip(p1,p2,p3)

        #get center of the triangular source
        north_shift = np.mean(y_rect)
        east_shift = np.mean(x_rect)
        depth = abs(np.mean(z_rect))
        
        #depth = z_rect[0]
        #calculate area of a trigular patche based on its corner coordinate
        #area = 0.5*|A×B|
        A   = p2 - p1
        B   = p3 - p1
        A_B = np.cross(A,B)
        area = 0.5*np.linalg.norm(A_B)*1e6 #km2 to m2
        #get shear modulus (rigidity) at the depth of the patch
        structure = velo_file
        mu=get_mu(structure,depth)
        moment = mu*area
        Mw = 2*np.log10(moment)/3 - 6.033 #get the moment Mw of this patch for 1m slip

        #km to m
        km = 1e3  # for convenience
        #--------------------------------------------------------------------
        #---then we get a double couple souce for the rake-parallel component---
        #--------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake, strike=strike,
            magnitude = Mw)

        result = engine.process(dc_source, static_target)
        target = 0
        N = result.request.targets[target].coords5[:, 2]
        E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux =  synth_disp['displacement.e']
        Uy =  synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']

        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)
        #3-D displacements are projected on LOS
        Uf = Uxv*InSARvec[:,0].reshape(numdata,1) + Uyv*InSARvec[:,1].reshape(numdata,1) + Uzv*InSARvec[:,2].reshape(numdata,1)
        U_pa[:,i] = Uf.flatten()

        #-----------------------------------------------------------------------
        #---then we get a double couple source for the rake-perpdicular component---
        #-----------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake + 90, strike=strike,
            magnitude = Mw)

        result = engine.process(dc_source, static_target)
        target = 0
        #N = result.request.targets[target].coords5[:, 2]
        #E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux = synth_disp['displacement.e']
        Uy = synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']

        #Ux,Uy,Uz = cal_syn_disp(xcoord,ycoord,zcoord,xparco,yparco,zparco,rake,1)
        #print("greenfunction time taken(s): {}".format(time.time() - t1))
        #pdb.set_trace()
        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)

        #3-D displacements are projected on LOS
        Uf = Uxv*InSARvec[:,0].reshape(numdata,1) + Uyv*InSARvec[:,1].reshape(numdata,1) + Uzv*InSARvec[:,2].reshape(numdata,1)
        U_pe[:,i] = Uf.flatten()

    greens = np.hstack((U_pa,U_pe))
    datavec = (InSARlos.T).reshape((-1,1))
    #print("greenfunction time taken(s): {}".format(time.time() - t1))
    return greens,datavec


###########------------------------GNSS data--------------------------------#######
# Green's fuction 5
# calcute the design matrix of Green's fuction of GNSS east, north and up dispalcements responding to rectangular patches
# if we call cutde
def grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake,nu):
    '''
    calculate the design matrix of Green's funtion relating GNSS 3-D displacements to the rake-parallel and rake-perpendicular components of rectangular patches
    
    note , green's funcation is based on cutde
    
    In:
    GNSScoord:  X[km] Y[km] Z[km] coordinates of GNSS stations
    GNSSdisp:   east, north, and up displacement components for GNSS stations 
    trired:     index numbers of vertices of rectangular patches
    p:          X[km] coordinate list for vertices
    q:          Y[km] coordinate list for vertices
    r:          Z[km] coordinate list for vertices
    rake:       unit is degree
    nu:         Poisson's ratio
    Output:  
    greens:  the design matrix of Green's functin
    datavec: data vector
    '''
    from cutde.halfspace import disp_matrix
    import numpy as np
    from math import pi
    import pdb

    nobs = GNSScoord.shape[0] * 3   # 3 * N_stations (E,N,U for each station)
    numpatch  = trired.shape[0]#number of rectangulars

    #a rectangular patch is represented by two trigangels
    #1......4
    #.  .   . 
    #.    . .
    #2......3
    trired_column1 = trired[:,0]
    trired_column2 = trired[:,1]
    trired_column3 = trired[:,2]
    trired_column4 = trired[:,3]
    #convert into 2D
    trired_column1 = trired_column1.reshape((numpatch,1))
    trired_column2 = trired_column2.reshape((numpatch,1))
    trired_column3 = trired_column3.reshape((numpatch,1))
    trired_column4 = trired_column4.reshape((numpatch,1))
    #the first  group of triangles is connected with the order of 123
    trired_triangle1 = np.hstack((trired_column1,trired_column2,trired_column3))
    #the second group of triangles is connected with the order of 134
    trired_triangle2 = np.hstack((trired_column1,trired_column3,trired_column4))
    
    fault_xyz = np.array((p.flatten(),q.flatten(),r.flatten())).T
    
    #-----We first calculate the design matrix of Green's function for the first  group of triangles----
    fault_tris1 = np.array(trired_triangle1,dtype = np.int64)
    fault_vertex1 = fault_xyz[fault_tris1]#triangle pars 
    #get disp-tri matrix
    disp_mat1 = disp_matrix(obs_pts = GNSScoord, tris = fault_vertex1, nu=nu)
    #get disp-tri matrix for strike,dip and tensile component
    #column1-strike column2-dip column3-tensile
    Matrix1_slipcom = disp_mat1.reshape((-1, 3))
    
    # set unit rake-parallel slip
    U1strike   = np.cos(rake*pi/180)
    U1dip      = np.sin(rake*pi/180)
    slip_U1    = np.array([U1strike,U1dip,0])
    #sum three slip components
    Matrix1_s1   = Matrix1_slipcom.dot(slip_U1.flatten())
    #get disp-U1 Matrix
    Matrix1_U1   =  Matrix1_s1.reshape((-1, numpatch)) 
    #range Matrix1_U1, order dispx_vec,dispy_vec,dispz_vec
    Matrix1_dispx1 = Matrix1_U1[0:nobs:3,:]
    Matrix1_dispy1 = Matrix1_U1[1:nobs:3,:]
    Matrix1_dispz1 = Matrix1_U1[2:nobs:3,:]
    #get green fuction for U1, 3-D displacements
    greens11 = np.vstack((Matrix1_dispx1, Matrix1_dispy1, Matrix1_dispz1))

    #set unit rake-perpendicular slip
    rake_ = rake + 90
    U2strike   = np.cos(rake_*pi/180)
    U2dip      = np.sin(rake_*pi/180)
    slip_U2    = np.array([U2strike,U2dip,0])
    #sum three slip components
    Matrix1_s2  = Matrix1_slipcom.dot(slip_U2.flatten())
    #get disp-U2 Matrix
    Matrix1_U2  = Matrix1_s2.reshape((-1, numpatch))
    #range Matrix1_U2, order dispx_vec,dispy_vec,dispz_vec
    Matrix1_dispx2 = Matrix1_U2[0:nobs:3,:]
    Matrix1_dispy2 = Matrix1_U2[1:nobs:3,:]
    Matrix1_dispz2 = Matrix1_U2[2:nobs:3,:]
    #get green fuction for U2, 3-D displacements 
    greens12 = np.vstack((Matrix1_dispx2, Matrix1_dispy2, Matrix1_dispz2))

    #combine the design Green's function matrices
    greens1 = np.hstack((greens11,greens12))
    
    #-----We then calculate the design matrix of Green's function for the second group of triangles----
    fault_tris2 = np.array(trired_triangle2,dtype = np.int64)
    fault_vertex2 = fault_xyz[fault_tris2]#triangle pars 
    #get disp-tri matrix
    disp_mat2 = disp_matrix(obs_pts = GNSScoord, tris = fault_vertex2, nu=nu)
    #get disp-tri matrix for strike,dip and tensile component
    #column1-strike column2-dip column3-tensile
    Matrix2_slipcom = disp_mat2.reshape((-1, 3))
    
    # set unit rake-parallel slip
    U1strike   = np.cos(rake*pi/180)
    U1dip      = np.sin(rake*pi/180)
    slip_U1    = np.array([U1strike,U1dip,0])
    #sum three slip components
    Matrix2_s1   = Matrix2_slipcom.dot(slip_U1.flatten())
    #get disp-U1 Matrix
    Matrix2_U1   =  Matrix2_s1.reshape((-1, numpatch)) 
    #range Matrix1_U1, order dispx_vec,dispy_vec,dispz_vec
    Matrix2_dispx1 = Matrix2_U1[0:nobs:3,:]
    Matrix2_dispy1 = Matrix2_U1[1:nobs:3,:]
    Matrix2_dispz1 = Matrix2_U1[2:nobs:3,:]
    #get green fuction for U1, 3-D displacements
    greens21 = np.vstack((Matrix2_dispx1, Matrix2_dispy1, Matrix2_dispz1))

    #set unit rake-perpendicular slip
    rake_ = rake + 90
    U2strike   = np.cos(rake_*pi/180)
    U2dip      = np.sin(rake_*pi/180)
    slip_U2    = np.array([U2strike,U2dip,0])
    #sum three slip components
    Matrix2_s2  = Matrix2_slipcom.dot(slip_U2.flatten())
    #get disp-U2 Matrix
    Matrix2_U2  = Matrix2_s2.reshape((-1, numpatch))
    #range Matrix1_U2, order dispx_vec,dispy_vec,dispz_vec
    Matrix2_dispx2 = Matrix2_U2[0:nobs:3,:]
    Matrix2_dispy2 = Matrix2_U2[1:nobs:3,:]
    Matrix2_dispz2 = Matrix2_U2[2:nobs:3,:]
    #get green fuction for U2, 3-D displacements
    greens22 = np.vstack((Matrix2_dispx2, Matrix2_dispy2, Matrix2_dispz2))

    #combine the design Green's function matrices
    greens2 = np.hstack((greens21,greens22))

    #greens1 plus greens2 result in the design Green's function of rectangular patches
    greens =  greens1 + greens2

    datavec = (GNSSdisp.T).reshape((-1,1))

    return greens,datavec


# Green's fuction 6
# calculate the design matrix of Green's fuction of GNSS east, north and up dispalcements responding to rectangular patches
# if we are based on the GF store
def grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake,green_store,store_id,velo_file):
    '''
    calculate the design matrix of Green's funtion relating GNSS 3-D displacements to the rake-parallel and rake-perpendicular components of rectangular patches
    
    note , green's funcation is based on GF store
    
    In:
    GNSScoord:   X[km] Y[km] Z[km] coordinates of GNSS stations
    GNSSdisp:    east, north, and up displacement components for GNSS stations 
    trired:      index numbers of vertices of rectangular patches
    p:           X[km] coordinate list for vertices
    q:           Y[km] coordinate list for vertices
    r:           Z[km] coordinate list for vertices
    rake:        unit is degree
    nu:          Poisson's ratio
    green_store: the path where the green store is saved
    store_id:    green function store identity
    velo_file:   velocity file
    Output:  
    greens:  the design matrix of Green's functin
    datavec: data vector
    '''   

    import numpy as np
    from math import pi
    import pdb
    import time
    from pyrocko import gf


    #get x, y, z coordinates for each corner of the rectangular patches
    p_corner,q_corner,r_corner = get_vertices_coordinate_rectangle(trired,p,q,r)
        
    #get coordinate for target GNSS stations
    xcoord = GNSScoord[:,0]
    ycoord = GNSScoord[:,1]
    zcoord = GNSScoord[:,2]
    
    numpar = trired.shape[0] #number of patches
    nobs = GNSSdisp.size  # 3 * N_stations (E,N,U for each station)
    
    #---start a GF strore engine---
    # The computation is performed by calling process on the engine
    # engine = gf.LocalEngine(store_dirs=['/mnt/hdisk2/gg_wei/GF_store/maduo_gf'])
    # store_id = 'maduo_gf'
    engine = gf.LocalEngine(store_dirs=[green_store])
    store_id = store_id
    
    #---set target surface field---
    easts = xcoord.flatten()
    norths = ycoord.flatten()
    km = 1e3  # for convenience
    # We initialize the static target
    static_target = gf.StaticTarget(
    north_shifts=norths*km,
    east_shifts=easts*km,
    # interpolation='nearest_neighbor',#or 'multilinear'
    interpolation='multilinear',
    store_id=store_id)
    
    #---compute green function---
    U_pa = np.zeros((nobs,numpar))#Green's matrix for the rake-parallel component
    U_pe = np.zeros((nobs,numpar))#Green's matrix for the rake-perpendicular component
    #t1 = time.time()
    for i in range(numpar):
        x_rect = p_corner[i,:]
        y_rect = q_corner[i,:]
        z_rect = r_corner[i,:]
        #pdb.set_trace()
        #t1 = time.time()
        #---calculate basically geometric parameters on each parameter---
        #p1'''''p4
        #'     '
        #'     '
        #p2'''''p3
  

        p1 = np.array([x_rect[0], y_rect[0], z_rect[0]])
        p2 = np.array([x_rect[1], y_rect[1], z_rect[1]])
        p3 = np.array([x_rect[3], y_rect[3], z_rect[3]])

        strike,dip = cal_strike_dip(p1,p2,p3)

        #get center of the rectangular source
        north_shift = np.mean(y_rect)
        east_shift = np.mean(x_rect)
        depth = abs(np.mean(z_rect))
        
        #km to m
        km = 1e3  # for convenience
        #get width by p1-p2
        width = np.sqrt((x_rect[0]-x_rect[1])**2+(y_rect[0]-y_rect[1])**2+(z_rect[0]-z_rect[1])**2)
        #get length by p1-p4
        length = np.sqrt((x_rect[0]-x_rect[3])**2+(y_rect[0]-y_rect[3])**2+(z_rect[0]-z_rect[3])**2)

        #get shear modulus (rigidity) at the depth of the patch
        structure = velo_file
        mu=get_mu(structure,depth)
        moment = mu*(width*km)*(length*km)
        Mw = 2*np.log10(moment)/3 - 6.033 #get the moment Mw of this patch for 1m slip

        #--------------------------------------------------------------------
        #---then we get a double couple souce for the rake-parallel component---
        #--------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake, strike=strike,
            magnitude = Mw)

        result = engine.process(dc_source, static_target)
        target = 0
        N = result.request.targets[target].coords5[:, 2]
        E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux = synth_disp['displacement.e']
        Uy = synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']
        
        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)

        tmp = np.vstack((Uxv,Uyv))
        Uf = np.vstack((tmp,Uzv))
        U_pa[:,i] = Uf.flatten()

        #---------------------------------------------------------------------------
        #---then we get a double couple source for the rake-perpdicular component---
        #---------------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake+90, strike=strike,
            magnitude = Mw)
        
        result = engine.process(dc_source, static_target)
        target = 0
        #N = result.request.targets[target].coords5[:, 2]
        #E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux =  synth_disp['displacement.e']
        Uy =  synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']

        #Ux,Uy,Uz = cal_syn_disp(xcoord,ycoord,zcoord,xparco,yparco,zparco,rake,1)
        #print("greenfunction time taken(s): {}".format(time.time() - t1))
        #pdb.set_trace()
        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)

        tmp = np.vstack((Uxv,Uyv))
        Uf = np.vstack((tmp,Uzv))
        U_pe[:,i] = Uf.flatten()

    greens = np.hstack((U_pa,U_pe))
    datavec = (GNSSdisp.T).reshape((-1,1))
    #print("greenfunction time taken(s): {}".format(time.time() - t1))
    return greens,datavec

# Green's fuction 7
# calculate the design matrix of Green's fuction of GNSS east, north and up dispalcements responding to triangular patches
# if we call cutde
def grn_fun_GNSS_tri_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake,nu):
    '''
    calculate the design matrix of Green's funtion relating InSAR LOS data to the rake-parallel and rake-perpendicular components of triangular patches
    
    note , green's funcation is based on cutde
    
    In:
    GNSScoord: X[km] Y[km] Z[km] coordinates of GNSS stations
    GNSSdisp:  east, north, up components corresponding to GNSS stations
    InSARlos:  displacememts[m] along the LOS
    data_cov:  covariance matrix for observations
    trired:    index numbers of vertices of triangular patches
    p:         X[km] coordinate list for vertices
    q:         Y[km] coordinate list for vertices
    r:         Z[km] coordinate list for vertices
    rake:      unit is degree
    nu:        Poisson's ratio

    Output:  
    greens:  the design matrix of Green's function
    datavec: data vector
    '''

    from cutde.halfspace import disp_matrix
    import numpy as np
    from math import pi
    import pdb
    
    
    nobs = GNSScoord.size
    numpar  = trired.shape[0]#number of triangles
    
    obscoord = GNSScoord#obs point
    #pdb.set_trace()
    fault_xyz = np.array((p.flatten(),q.flatten(),r.flatten())).T
    fault_tris = np.array(trired,dtype = np.int64)
    fault_vertex = fault_xyz[fault_tris]#triangle pars 
    
    #------get disp-tri matrix------
    disp_mat = disp_matrix(obs_pts = obscoord, tris = fault_vertex, nu=nu)
    #get disp-tri matrix for strike,dip and tensile component
    #column1-strike column2-dip column3-tensile
    Matrix_slipcom = disp_mat.reshape((-1, 3))
    
    #------for slip component(U1) parallel with rake vector------
    U1strike   = np.cos(rake*pi/180)
    U1dip      = np.sin(rake*pi/180)
    slip_U1    = np.array([U1strike,U1dip,0])
    #sum three slip components
    Matrix_s1   = Matrix_slipcom.dot(slip_U1.flatten())
    #get disp-U1 Matrix
    Matrix_U1  = Matrix_s1.reshape((-1, numpar))
    #range Matrix_U1, order dispx_vec,dispy_vec,dispz_vec
    Matrix_dispx1 = Matrix_U1[0:nobs:3,:]
    Matrix_dispy1 = Matrix_U1[1:nobs:3,:]
    Matrix_dispz1 = Matrix_U1[2:nobs:3,:]
    #get green fuction for U1 
    greens1 = np.vstack((Matrix_dispx1, Matrix_dispy1, Matrix_dispz1))
    
    
    #------for slip component(U2) perpendicular with rake vector------
    rake = rake + 90
    U2strike   = np.cos(rake*pi/180)
    U2dip      = np.sin(rake*pi/180)
    slip_U2    = np.array([U2strike,U2dip,0])
    #sum three slip components
    Matrix_s2  = Matrix_slipcom.dot(slip_U2.flatten())
    #get disp-U2 Matrix
    Matrix_U2  = Matrix_s2.reshape((-1, numpar))
    #range Matrix_U2, order dispx_vec,dispy_vec,dispz_vec
    Matrix_dispx2 = Matrix_U2[0:nobs:3,:]
    Matrix_dispy2 = Matrix_U2[1:nobs:3,:]
    Matrix_dispz2 = Matrix_U2[2:nobs:3,:]
    #get green fuction for U2
    greens2 = np.vstack((Matrix_dispx2, Matrix_dispy2, Matrix_dispz2))
    
    greens = np.hstack((greens1,greens2))

    datavec = (GNSSdisp.T).reshape((-1,1))
    #pdb.set_trace()
    return greens,datavec

# Green's fuction 8
# calculate the design matrix of Green's fuction of GNSS east, north and up dispalcements responding to triangular patches
# if we are based on the GF store
def grn_fun_GNSS_tri_store(GNSScoord,GNSSdisp,trired,p,q,r,rake,green_store,store_id,velo_file):
    '''
    calculate the design matrix of Green's funtion relating GNSS 3-D displacements to the rake-parallel and rake-perpendicular components of triangular patches
    
    note, green's funcation is based on GF store
    
    In:
    GNSScoord:   X[km] Y[km] Z[km] coordinates of GNSS stations
    GNSSdisp:    east, north, and up displacement components for GNSS stations 
    trired:      index numbers of vertices of triangular patches
    p:           X[km] coordinate list for vertices
    q:           Y[km] coordinate list for vertices
    r:           Z[km] coordinate list for vertices
    rake:        unit is degree
    nu:          Poisson's ratio
    green_store: the path where the green store is saved
    store_id:    green function store identity
    velo_file:   velocity file

    Output:  
    greens:  the design matrix of Green's function
    datavec: data vector
    '''   

    import numpy as np
    from math import pi
    import pdb
    import time
    from pyrocko import gf


    #get x, y, z coordinates for each corner of the triangular patches
    p_corner,q_corner,r_corner = get_vertices_coordinate_triangle(trired,p,q,r)
        
    #get coordinate for target GNSS stations
    xcoord = GNSScoord[:,0]
    ycoord = GNSScoord[:,1]
    zcoord = GNSScoord[:,2]
    
    numpatch = trired.shape[0] #number of patches
    nobs  = GNSSdisp.size  #number of data point,triple for number of GNSS stations
    
    #---start a GF strore engine---
    # The computation is performed by calling process on the engine
    # engine = gf.LocalEngine(store_dirs=['/mnt/hdisk2/gg_wei/GF_store/maduo_gf'])
    # store_id = 'maduo_gf'
    engine = gf.LocalEngine(store_dirs=[green_store])
    store_id = store_id
    
    #---set target surface field---
    easts = xcoord.flatten()
    norths = ycoord.flatten()
    km = 1e3  # for convenience
    # We initialize the static target
    static_target = gf.StaticTarget(
    north_shifts=norths*km,
    east_shifts=easts*km,
    # interpolation='nearest_neighbor',#or 'multilinear'
    interpolation='multilinear',
    store_id=store_id)
    
    #---compute green function---
    U_pa = np.zeros((nobs,numpatch))#Green's matrix for the rake-parallel component
    U_pe = np.zeros((nobs,numpatch))#Green's matrix for the rake-perpendicular component
    #t1 = time.time()
    for i in range(numpatch):
        x_rect = p_corner[i,:]
        y_rect = q_corner[i,:]
        z_rect = r_corner[i,:]
        #pdb.set_trace()
        #t1 = time.time()
        #---calculate basically geometric parameters on each parameter---
        #p1
        #'  '
        #'    ' 
        #p2'''''p3
  
        p1 = np.array([x_rect[0], y_rect[0], z_rect[0]])
        p2 = np.array([x_rect[1], y_rect[1], z_rect[1]])
        p3 = np.array([x_rect[2], y_rect[2], z_rect[2]])

        strike,dip = cal_strike_dip(p1,p2,p3)
        # pdb.set_trace() 
        #get center of the rectangular source
        north_shift = np.mean(y_rect)
        east_shift = np.mean(x_rect)
        depth = abs(np.mean(z_rect))

        #calculate area of a trigular patche based on its corner coordinate
        #area = 0.5*|A×B|
        A   = p2 - p1
        B   = p3 - p1
        A_B = np.cross(A,B)
        area = 0.5*np.linalg.norm(A_B)*1e6 #km2 to m2
        #get shear modulus (rigidity) at the depth of the patch
        structure = velo_file
        mu=get_mu(structure,depth)
        moment = mu*area
        Mw = 2*np.log10(moment)/3 - 6.033 #get the moment Mw of this patch for 1m slip

        #km to m
        km = 1e3  # for convenience
        #--------------------------------------------------------------------
        #---then we get a double couple souce for the rake-parallel component---
        #--------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake, strike=strike,
            magnitude = Mw)

        result = engine.process(dc_source, static_target)
        target = 0
        N = result.request.targets[target].coords5[:, 2]
        E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux = synth_disp['displacement.e']
        Uy = synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']
        
        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)

        tmp = np.vstack((Uxv,Uyv))
        Uf = np.vstack((tmp,Uzv))
        U_pa[:,i] = Uf.flatten()

        #---------------------------------------------------------------------------
        #---then we get a double couple source for the rake-perpdicular component---
        #---------------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake+90, strike=strike,
            magnitude = Mw)
        
        result = engine.process(dc_source, static_target)
        target = 0
        #N = result.request.targets[target].coords5[:, 2]
        #E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux =  synth_disp['displacement.e']
        Uy =  synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']

        #Ux,Uy,Uz = cal_syn_disp(xcoord,ycoord,zcoord,xparco,yparco,zparco,rake,1)
        #print("greenfunction time taken(s): {}".format(time.time() - t1))
        #pdb.set_trace()
        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)

        tmp = np.vstack((Uxv,Uyv))
        Uf = np.vstack((tmp,Uzv))
        U_pe[:,i] = Uf.flatten()

    greens = np.hstack((U_pa,U_pe))
    datavec = (GNSSdisp.T).reshape((-1,1))
    #print("greenfunction time taken(s): {}".format(time.time() - t1))
    return greens,datavec
###########------------------------Level data--------------------------------#######

# Green's fuction 9
# calculate the design matrix of Green's fuction of Levelling up dispalcements responding to rectangular patches
# if we call cutde
def grn_fun_level_rect_cutde(levelcoord,leveldisp,trired,p,q,r,rake,nu):
    '''
    calculate the design matrix of Green's funtion relating level up displacements to the rake-parallel and rake-perpendicular components of rectangular patches
    
    note , green's funcation is based on cutde
    
    In:
    levelcoord:  X[km] Y[km] Z[km] coordinates of level stations
    leveldisp:   up displacement components for level stations 
    trired:      index numbers of vertices of rectangular patches
    p:           X[km] coordinate list for vertices
    q:           Y[km] coordinate list for vertices
    r:           Z[km] coordinate list for vertices
    rake:        unit is degree
    nu:          Poisson's ratio
    Output:  
    greens:      the design matrix of Green's functin
    datavec:     data vector
    '''
    from cutde.halfspace import disp_matrix
    import numpy as np
    from math import pi
    import pdb

    numdata = leveldisp.size #becaused 
    numpatch  = trired.shape[0]#number of rectangulars

    #a rectangular patch is represented by two trigangels
    #1......4
    #.  .   . 
    #.    . .
    #2......3
    trired_column1 = trired[:,0]
    trired_column2 = trired[:,1]
    trired_column3 = trired[:,2]
    trired_column4 = trired[:,3]
    #convert into 2D
    trired_column1 = trired_column1.reshape((numpatch,1))
    trired_column2 = trired_column2.reshape((numpatch,1))
    trired_column3 = trired_column3.reshape((numpatch,1))
    trired_column4 = trired_column4.reshape((numpatch,1))
    #the first  group of triangles is connected with the order of 123
    trired_triangle1 = np.hstack((trired_column1,trired_column2,trired_column3))
    #the second group of triangles is connected with the order of 134
    trired_triangle2 = np.hstack((trired_column1,trired_column3,trired_column4))
    
    fault_xyz = np.array((p.flatten(),q.flatten(),r.flatten())).T
    
    #-----We first calculate the design matrix of Green's function for the first  group of triangles----
    fault_tris1 = np.array(trired_triangle1,dtype = np.int64)
    fault_vertex1 = fault_xyz[fault_tris1]#triangle pars 
    #get disp-tri matrix
    disp_mat1 = disp_matrix(obs_pts = levelcoord, tris = fault_vertex1, nu=nu)
    #get disp-tri matrix for strike,dip and tensile component
    #column1-strike column2-dip column3-tensile
    Matrix1_slipcom = disp_mat1.reshape((-1, 3))
    
    # set unit rake-parallel slip
    U1strike   = np.cos(rake*pi/180)
    U1dip      = np.sin(rake*pi/180)
    slip_U1    = np.array([U1strike,U1dip,0])
    #sum three slip components
    Matrix1_s1   = Matrix1_slipcom.dot(slip_U1.flatten())
    #get disp-U1 Matrix
    Matrix1_U1   =  Matrix1_s1.reshape((-1, numpatch)) 
    #range Matrix1_U1, order dispx_vec,dispy_vec,dispz_vec
    Matrix1_dispx1 = Matrix1_U1[0:numdata*3:3,:]
    Matrix1_dispy1 = Matrix1_U1[1:numdata*3:3,:]
    Matrix1_dispz1 = Matrix1_U1[2:numdata*3:3,:]
    #get green fuction for U1, up displacements
    greens11 = Matrix1_dispz1

    #set unit rake-perpendicular slip
    rake_ = rake + 90
    U2strike   = np.cos(rake_*pi/180)
    U2dip      = np.sin(rake_*pi/180)
    slip_U2    = np.array([U2strike,U2dip,0])
    #sum three slip components
    Matrix1_s2  = Matrix1_slipcom.dot(slip_U2.flatten())
    #get disp-U2 Matrix
    Matrix1_U2  = Matrix1_s2.reshape((-1, numpatch))
    #range Matrix1_U2, order dispx_vec,dispy_vec,dispz_vec
    Matrix1_dispx2 = Matrix1_U2[0:numdata*3:3,:]
    Matrix1_dispy2 = Matrix1_U2[1:numdata*3:3,:]
    Matrix1_dispz2 = Matrix1_U2[2:numdata*3:3,:]
    #get green fuction for U2, up displacements 
    greens12 =  Matrix1_dispz2

    #combine the design Green's function matrices
    greens1 = np.hstack((greens11,greens12))
    
    #-----We then calculate the design matrix of Green's function for the second group of triangles----
    fault_tris2 = np.array(trired_triangle2,dtype = np.int64)
    fault_vertex2 = fault_xyz[fault_tris2]#triangle pars 
    #get disp-tri matrix
    disp_mat2 = disp_matrix(obs_pts = levelcoord, tris = fault_vertex2, nu=nu)
    #get disp-tri matrix for strike,dip and tensile component
    #column1-strike column2-dip column3-tensile
    Matrix2_slipcom = disp_mat2.reshape((-1, 3))
    
    # set unit rake-parallel slip
    U1strike   = np.cos(rake*pi/180)
    U1dip      = np.sin(rake*pi/180)
    slip_U1    = np.array([U1strike,U1dip,0])
    #sum three slip components
    Matrix2_s1   = Matrix2_slipcom.dot(slip_U1.flatten())
    #get disp-U1 Matrix
    Matrix2_U1   =  Matrix2_s1.reshape((-1, numpatch)) 
    #range Matrix1_U1, order dispx_vec,dispy_vec,dispz_vec
    Matrix2_dispx1 = Matrix2_U1[0:numdata*3:3,:]
    Matrix2_dispy1 = Matrix2_U1[1:numdata*3:3,:]
    Matrix2_dispz1 = Matrix2_U1[2:numdata*3:3,:]
    #get green fuction for U1, up displacements
    greens21 = Matrix2_dispz1

    #set unit rake-perpendicular slip
    rake_ = rake + 90
    U2strike   = np.cos(rake_*pi/180)
    U2dip      = np.sin(rake_*pi/180)
    slip_U2    = np.array([U2strike,U2dip,0])
    #sum three slip components
    Matrix2_s2  = Matrix2_slipcom.dot(slip_U2.flatten())
    #get disp-U2 Matrix
    Matrix2_U2  = Matrix2_s2.reshape((-1, numpatch))
    #range Matrix1_U2, order dispx_vec,dispy_vec,dispz_vec
    Matrix2_dispx2 = Matrix2_U2[0:numdata*3:3,:]
    Matrix2_dispy2 = Matrix2_U2[1:numdata*3:3,:]
    Matrix2_dispz2 = Matrix2_U2[2:numdata*3:3,:]
    #get green fuction for U2, up displacements
    greens22 = Matrix2_dispz2

    #combine the design Green's function matrices
    greens2 = np.hstack((greens21,greens22))

    #greens1 plus greens2 result in the design Green's function of rectangular patches
    greens =  greens1 + greens2

    datavec = (leveldisp.T).reshape((-1,1))

    return greens,datavec

# Green's fuction 10
# calculate the design matrix of Green's fuction of Levelling up dispalcements responding to rectangular patches
# if we are based on GF stores
def grn_fun_level_rect_store(levelcoord,leveldisp,trired,p,q,r,rake,green_store,store_id,velo_file):
    '''
    calculate the design matrix of Green's funtion relating level up displacements to the rake-parallel and rake-perpendicular components of rectangular patches
    
    note , green's funcation is based on GF store
    
    In:
    levelcoord:   X[km] Y[km] Z[km] coordinates of GNSS stations
    leveldisp:    east, north, and up displacement components for GNSS stations 
    trired:       index numbers of vertices of rectangular patches
    p:            X[km] coordinate list for vertices
    q:            Y[km] coordinate list for vertices
    r:            Z[km] coordinate list for vertices
    rake:         unit is degree
    nu:           Poisson's ratio
    green_store:  the path where the green store is saved
    store_id:     green function store identity
    velo_file:    velocity file

    Output:  
    greens:  the design matrix of Green's functin
    datavec: data vector
    '''   

    import numpy as np
    from math import pi
    import pdb
    import time
    from pyrocko import gf


    #get x, y, z coordinates for each corner of the rectangular patches
    p_corner,q_corner,r_corner = get_vertices_coordinate_rectangle(trired,p,q,r)
        
    #get coordinate for target level stations
    xcoord = levelcoord[:,0]
    ycoord = levelcoord[:,1]
    zcoord = levelcoord[:,2]
    
    numpar = trired.shape[0] #number of patches
    numdata = leveldisp.size  #number of data point
    
    #---start a GF strore engine---
    # The computation is performed by calling process on the engine
    # engine = gf.LocalEngine(store_dirs=['/mnt/hdisk2/gg_wei/GF_store/maduo_gf'])
    # store_id = 'maduo_gf'
    engine = gf.LocalEngine(store_dirs=[green_store])
    store_id = store_id
    
    #---set target surface field---
    easts = xcoord.flatten()
    norths = ycoord.flatten()
    km = 1e3  # for convenience
    # We initialize the static target
    static_target = gf.StaticTarget(
    north_shifts=norths*km,
    east_shifts=easts*km,
    # interpolation='nearest_neighbor',#or 'multilinear'
    interpolation='multilinear',
    store_id=store_id)
    
    #---compute green function---
    U_pa = np.zeros((numdata,numpar))#Green's matrix for the rake-parallel component
    U_pe = np.zeros((numdata,numpar))#Green's matrix for the rake-perpendicular component
    #t1 = time.time()
    for i in range(numpar):
        x_rect = p_corner[i,:]
        y_rect = q_corner[i,:]
        z_rect = r_corner[i,:]
        #pdb.set_trace()
        #t1 = time.time()
        #---calculate basically geometric parameters on each parameter---
        #p1'''''p4
        #'     '
        #'     '
        #p2'''''p3
  

        p1 = np.array([x_rect[0], y_rect[0], z_rect[0]])
        p2 = np.array([x_rect[1], y_rect[1], z_rect[1]])
        p3 = np.array([x_rect[3], y_rect[3], z_rect[3]])

        strike,dip = cal_strike_dip(p1,p2,p3)

        #get center of the rectangular source
        north_shift = np.mean(y_rect)
        east_shift = np.mean(x_rect)
        depth = abs(np.mean(z_rect))
        
        #km to m
        km = 1e3  # for convenience
        #get width by p1-p2
        width = np.sqrt((x_rect[0]-x_rect[1])**2+(y_rect[0]-y_rect[1])**2+(z_rect[0]-z_rect[1])**2)
        #get length by p1-p4
        length = np.sqrt((x_rect[0]-x_rect[3])**2+(y_rect[0]-y_rect[3])**2+(z_rect[0]-z_rect[3])**2)

        #get shear modulus (rigidity) at the depth of the patch
        structure = velo_file
        mu=get_mu(structure,depth)
        moment = mu*(width*km)*(length*km)
        Mw = 2*np.log10(moment)/3 - 6.033 #get the moment Mw of this patch for 1m slip

        #--------------------------------------------------------------------
        #---then we get a double couple souce for the rake-parallel component---
        #--------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake, strike=strike,
            magnitude = Mw)

        result = engine.process(dc_source, static_target)
        target = 0
        N = result.request.targets[target].coords5[:, 2]
        E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux = synth_disp['displacement.e']
        Uy = synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']
        
        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)

        Uf = Uzv
        U_pa[:,i] = Uf.flatten()

        #---------------------------------------------------------------------------
        #---then we get a double couple source for the rake-perpdicular component---
        #---------------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake+90, strike=strike,
            magnitude = Mw)
        
        result = engine.process(dc_source, static_target)
        target = 0
        #N = result.request.targets[target].coords5[:, 2]
        #E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux =  synth_disp['displacement.e']
        Uy =  synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']

        #Ux,Uy,Uz = cal_syn_disp(xcoord,ycoord,zcoord,xparco,yparco,zparco,rake,1)
        #print("greenfunction time taken(s): {}".format(time.time() - t1))
        #pdb.set_trace()
        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)

        Uf = Uzv
        U_pe[:,i] = Uf.flatten()

    greens = np.hstack((U_pa,U_pe))
    datavec = (leveldisp.T).reshape((-1,1))
    #print("greenfunction time taken(s): {}".format(time.time() - t1))
    return greens,datavec

# Green's fuction 11
# calculate the design matrix of Green's fuction of Levelling up dispalcements responding to triangular patches
# if we call cutde
def grn_fun_level_tri_cutde(levelcoord,leveldisp,trired,p,q,r,rake,nu):
    '''
    calculate the design matrix of Green's funtion relating level up dispalcement data to the rake-parallel and rake-perpendicular components of triangular patches
    
    note , green's funcation is based on cutde
    
    In:
    levelcoord: X[km] Y[km] Z[km] coordinates of level stations
    leveldisp:  up components corresponding to level stations
    trired:     index numbers of vertices of triangular patches
    p:          X[km] coordinate list for vertices
    q:          Y[km] coordinate list for vertices
    r:          Z[km] coordinate list for vertices
    rake:       unit is degree
    nu:         Poisson's ratio

    Output:  
    greens:  the design matrix of Green's function
    datavec: data vector
    '''

    from cutde.halfspace import disp_matrix
    import numpy as np
    from math import pi
    import pdb

    numdata = leveldisp.size*3 #cutde will calculate 3-D displacements
    numpar  = trired.shape[0]#number of triangles
    
    obscoord = levelcoord#obs point
    #pdb.set_trace()
    fault_xyz = np.array((p.flatten(),q.flatten(),r.flatten())).T
    fault_tris = np.array(trired,dtype = np.int64)
    fault_vertex = fault_xyz[fault_tris]#triangle pars 
    
    #------get disp-tri matrix------
    disp_mat = disp_matrix(obs_pts = obscoord, tris = fault_vertex, nu=nu)
    #get disp-tri matrix for strike,dip and tensile component
    #column1-strike column2-dip column3-tensile
    Matrix_slipcom = disp_mat.reshape((-1, 3))
    
    #------for slip component(U1) parallel with rake vector------
    U1strike   = np.cos(rake*pi/180)
    U1dip      = np.sin(rake*pi/180)
    slip_U1    = np.array([U1strike,U1dip,0])
    #sum three slip components
    Matrix_s1   = Matrix_slipcom.dot(slip_U1.flatten())
    #get disp-U1 Matrix
    Matrix_U1  = Matrix_s1.reshape((-1, numpar))
    #range Matrix_U1, order dispx_vec,dispy_vec,dispz_vec
    Matrix_dispx1 = Matrix_U1[0:numdata:3,:]
    Matrix_dispy1 = Matrix_U1[1:numdata:3,:]
    Matrix_dispz1 = Matrix_U1[2:numdata:3,:]
    #get green fuction for U1, up displacements
    greens1 = Matrix_dispz1
    
    
    #------for slip component(U2) perpendicular with rake vector------
    rake = rake + 90
    U2strike   = np.cos(rake*pi/180)
    U2dip      = np.sin(rake*pi/180)
    slip_U2    = np.array([U2strike,U2dip,0])
    #sum three slip components
    Matrix_s2  = Matrix_slipcom.dot(slip_U2.flatten())
    #get disp-U2 Matrix
    Matrix_U2  = Matrix_s2.reshape((-1, numpar))
    #range Matrix_U2, order dispx_vec,dispy_vec,dispz_vec
    Matrix_dispx2 = Matrix_U2[0:numdata:3,:]
    Matrix_dispy2 = Matrix_U2[1:numdata:3,:]
    Matrix_dispz2 = Matrix_U2[2:numdata:3,:]
    #get green fuction for U2, up displacements
    greens2 = Matrix_dispz2
    
    greens = np.hstack((greens1,greens2))

    datavec = (leveldisp.T).reshape((-1,1))
    #pdb.set_trace()
    return greens,datavec

# Green's fuction 12
# calculate the design matrix of Green's fuction of levelling up dispalcements responding to triangular patches
# if we are based on GF stores
def grn_fun_level_tri_store(levelcoord,leveldisp,trired,p,q,r,rake,green_store,store_id,velo_file):
    '''
    calculate the design matrix of Green's funtion relating GNSS 3-D displacements to the rake-parallel and rake-perpendicular components of triangular patches
    
    note, green's funcation is based on GF store
    
    In:
    levelcoord:   X[km] Y[km] Z[km] coordinates of level stations
    leveldisp:    up displacement components for level stations 
    trired:       index numbers of vertices of triangular patches
    p:            X[km] coordinate list for vertices
    q:            Y[km] coordinate list for vertices
    r:            Z[km] coordinate list for vertices
    rake:         unit is degree
    nu:           Poisson's ratio
    green_store:  the path where the green store is saved
    store_id:     green function store identity
    velo_file:    velocity file

    Output:  
    greens:  the design matrix of Green's function
    datavec: data vector
    '''   

    import numpy as np
    from math import pi
    import pdb
    import time
    from pyrocko import gf


    #get x, y, z coordinates for each corner of the triangular patches
    p_corner,q_corner,r_corner = get_vertices_coordinate_triangle(trired,p,q,r)
        
    #get coordinate for target GNSS stations
    xcoord = levelcoord[:,0]
    ycoord = levelcoord[:,1]
    zcoord = levelcoord[:,2]
    
    numpatch = trired.shape[0] #number of patches
    numdata  = leveldisp.size  #number of data point,triple for number of GNSS stations
    
    #---start a GF strore engine---
    # The computation is performed by calling process on the engine
    # engine = gf.LocalEngine(store_dirs=['/mnt/hdisk2/gg_wei/GF_store/maduo_gf'])
    # store_id = 'maduo_gf'
    engine = gf.LocalEngine(store_dirs=[green_store])
    store_id = store_id
    
    #---set target surface field---
    easts = xcoord.flatten()
    norths = ycoord.flatten()
    km = 1e3  # for convenience
    # We initialize the static target
    static_target = gf.StaticTarget(
    north_shifts=norths*km,
    east_shifts=easts*km,
    # interpolation='nearest_neighbor',#or 'multilinear'
    interpolation='multilinear',
    store_id=store_id)
    
    #---compute green function---
    U_pa = np.zeros((numdata,numpatch))#Green's matrix for the rake-parallel component
    U_pe = np.zeros((numdata,numpatch))#Green's matrix for the rake-perpendicular component
    #t1 = time.time()
    for i in range(numpatch):
        x_rect = p_corner[i,:]
        y_rect = q_corner[i,:]
        z_rect = r_corner[i,:]
        #pdb.set_trace()
        #t1 = time.time()
        #---calculate basically geometric parameters on each parameter---
        #p1
        #'  '
        #'    ' 
        #p2'''''p3
  
        p1 = np.array([x_rect[0], y_rect[0], z_rect[0]])
        p2 = np.array([x_rect[1], y_rect[1], z_rect[1]])
        p3 = np.array([x_rect[2], y_rect[2], z_rect[2]])

        strike,dip = cal_strike_dip(p1,p2,p3)
        # pdb.set_trace()
        #get center of the rectangular source
        north_shift = np.mean(y_rect)
        east_shift  = np.mean(x_rect)
        depth       = abs(np.mean(z_rect))

        #calculate area of a trigular patche based on its corner coordinate
        #area = 0.5*|A×B|
        A   = p2 - p1
        B   = p3 - p1
        A_B = np.cross(A,B)
        area = 0.5*np.linalg.norm(A_B)*1e6 #km2 to m2
        #get shear modulus (rigidity) at the depth of the patch
        structure = velo_file
        mu=get_mu(structure,depth)
        moment = mu*area
        Mw = 2*np.log10(moment)/3 - 6.033 #get the moment Mw of this patch for 1m slip

        #km to m
        km = 1e3  # for convenience
        #--------------------------------------------------------------------
        #---then we get a double couple souce for the rake-parallel component---
        #--------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake, strike=strike,
            magnitude = Mw)

        result = engine.process(dc_source, static_target)
        target = 0
        N = result.request.targets[target].coords5[:, 2]
        E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux = synth_disp['displacement.e']
        Uy = synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']
        
        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)

        U_pa[:,i] = Uzv.flatten()

        #---------------------------------------------------------------------------
        #---then we get a double couple source for the rake-perpdicular component---
        #---------------------------------------------------------------------------
        dc_source = gf.DCSource(
            lat=0, lon=0,
            north_shift=north_shift*km, east_shift=east_shift*km, depth=depth*km,
            dip=dip, rake=rake+90, strike=strike,
            magnitude = Mw)
        
        result = engine.process(dc_source, static_target)
        target = 0
        #N = result.request.targets[target].coords5[:, 2]
        #E = result.request.targets[target].coords5[:, 3]
        synth_disp = result.results_list[0][target].result
        Ux =  synth_disp['displacement.e']
        Uy =  synth_disp['displacement.n']
        Uz = -synth_disp['displacement.d']

        #Ux,Uy,Uz = cal_syn_disp(xcoord,ycoord,zcoord,xparco,yparco,zparco,rake,1)
        #print("greenfunction time taken(s): {}".format(time.time() - t1))
        #pdb.set_trace()
        Uxv = Ux.reshape(Ux.size,1)
        Uyv = Uy.reshape(Uy.size,1)
        Uzv = Uz.reshape(Uz.size,1)

        U_pe[:,i] = Uzv.flatten()

    greens = np.hstack((U_pa,U_pe))
    datavec = (leveldisp.T).reshape((-1,1))
    #print("greenfunction time taken(s): {}".format(time.time() - t1))
    return greens,datavec



def cal_strike_dip(p1,p2,p3):
    '''
    calculate the strike and dip angle of a patch based on their corner coordinates
    In:
    p1:coordinate array of corner 1
    p2:coordiante array of corner 2
    p3:coordinate array of corner 3
    Output:
    strike: strike angle[degree]
    dip:    dip    angle[degree]
    '''
    #p1'''''p4
    #'  .   '
    #'    . '
    #p2'''''p3
    import numpy as np
    from math import pi
    import pdb

    A=p2-p1
    B=p3-p1
    normVec=np.cross(A,B)
    normVec=normVec/np.linalg.norm(normVec)#normalize it

    eY = np.array([0,1,0]) #the unit direction vector along the north direction
    eZ = np.array([0,0,1]) #the unit direction vector along the up direction
        
    strikeVec =  np.cross(eZ,normVec)#the direction vector along the fault strike
    strikeVec =  strikeVec/np.linalg.norm(strikeVec)#normalize it to the unit vector
    # pdb.set_trace()
    #get dip and strike
    dipAng = np.arccos(np.dot(normVec,eZ))*180/pi   #values is between 0 and 180
    strAng = np.arccos(np.dot(strikeVec,eY))*180/pi #values is between 0 and 180
    #because the strike angle should actually be between 0 and 360, we should adjust if the quadrant of the fault strike direction is 3 or 4
    if strikeVec[0] < 0:#we are in the 3rd or 4th quadrant, the current value is actually under counter-clockwise direction 
                        # we need corret it to be clockwise direction
        strAng = 360 - strAng

    if dipAng > 90:# the fault plane is not on the right-hand side,we need reverse the fault direction
        if strAng > 180:
            strAng = strAng - 180
        else:
            strAng = strAng + 180
            dipAng = 180 - dipAng#keep the dip angle between 0 and 90 
    
    return strAng, dipAng

def get_vertices_coordinate_triangle(trired,p,q,r):
    #get  x, y, z coordinates for each corner of the triangular patches
    import numpy as np
    #create matrix to save x, y, z coordinates for each corner of the rectangular plane
    p_corner = np.full_like(trired,0)
    q_corner = np.full_like(trired,0)
    r_corner = np.full_like(trired,0)
        
    for i in range(trired.shape[0]):
        
        p_corner[i,0] = p[int(trired[i,0])]
        p_corner[i,1] = p[int(trired[i,1])]
        p_corner[i,2] = p[int(trired[i,2])]

        q_corner[i,0] = q[int(trired[i,0])]
        q_corner[i,1] = q[int(trired[i,1])]
        q_corner[i,2] = q[int(trired[i,2])]

        r_corner[i,0] = r[int(trired[i,0])]
        r_corner[i,1] = r[int(trired[i,1])]
        r_corner[i,2] = r[int(trired[i,2])]
        
    return p_corner,q_corner,r_corner

def get_vertices_coordinate_rectangle(trired,p,q,r):
    #get  x, y, z coordinates for each corner of the rectangular patches
    import numpy as np
    #create matrix to save x, y, z coordinates for each corner of the rectangular plane
    p_corner = np.full_like(trired,0)
    q_corner = np.full_like(trired,0)
    r_corner = np.full_like(trired,0)
        
    for i in range(trired.shape[0]):
        
        p_corner[i,0] = p[int(trired[i,0])]
        p_corner[i,1] = p[int(trired[i,1])]
        p_corner[i,2] = p[int(trired[i,2])]
        p_corner[i,3] = p[int(trired[i,3])]

        q_corner[i,0] = q[int(trired[i,0])]
        q_corner[i,1] = q[int(trired[i,1])]
        q_corner[i,2] = q[int(trired[i,2])]
        q_corner[i,3] = q[int(trired[i,3])]

        r_corner[i,0] = r[int(trired[i,0])]
        r_corner[i,1] = r[int(trired[i,1])]
        r_corner[i,2] = r[int(trired[i,2])]
        r_corner[i,3] = r[int(trired[i,3])]
        
    return p_corner,q_corner,r_corner

def get_mu(velo_file,zs): #need to be modified
    '''
    Look in structure model and compute rigidity given a source depth
    
    IN:
        velo_file: velocity model file [Depth(km), p-wave-velocity(km/s), s-wave-velocity(km/s), Qp, Qs]
        zs:  depth in km at which you want to compute mu
        
    OUT:
        mu: Rigidity in Pa
    '''
    import numpy as np
    from numpy import nonzero
    import pdb

    
    structure = np.loadtxt(velo_file)
    # pdb.set_trace()
    if len(structure)>1: #Model is more than just the halfspace
        Z=structure[:,0]
        #Which layer do I want?
        i=nonzero(zs>Z)[0]
        if i.size==0: #It's in top layer
            imu=0
        else:
            imu=max(i)
        if imu>=structure.shape[0]:
            imu=imu-1#It's int the half-space
        mu=((1000*structure[imu,2])**2)*structure[imu,3]*1000
        
        #print "Rigidity at z="+str(zs)+' is, mu = '+str(mu/1e9)+'GPa'
    else: #Model is a halfspace
        mu=((1000*structure[0,1])**2)*structure[0,3]*1000
    
    return mu