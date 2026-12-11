'''
python3 srcript

1, posterior_single_rectangular_source
1b, posterior_single_rectangular_source_sd (slip analytically marginalized, time-invariant)
1c, posterior_single_rectangular_source_sd_td (slip analytically marginalized, time-dependent)
2, posterior_multi_rectangular_source
3, posterior_single_rhombus_source_i (rhombus source, model and data in lon/lat)
posterior_Nepal_Himalaya_geometry(not done)
'''

def posterior_single_rectangular_source(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file):

    '''
    This designs a posterior function for source parameters of a single rectangular source
    
    IN:
        model: source parameters of a rectangular source
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio   
        velo_file: the velocity structure file   
    OUT:
        a value of the posterior function for source parameters given observations
    '''
    from foward_model import grn_fun_InSAR_rect_cutde
    from foward_model import grn_fun_InSAR_rect_store
 
    from foward_model import grn_fun_GNSS_rect_cutde
    from foward_model import grn_fun_GNSS_rect_store
 
    from foward_model import grn_fun_level_rect_cutde
    from foward_model import grn_fun_level_rect_store



    from geometry import makemesh_rectangular_source


    from math import radians
    import math
    import numpy as np
    import pdb


    # get source parameters of a rectangular fault plane
    x_east        = model[0]
    y_north       = model[1]
    centri_depth  = model[2]
    strike        = model[3]
    dip           = model[4]
    length        = model[5]
    width         = model[6]
    rake   = model[7] #unit is degree
    # rake          = radians(rake_degree)
    slip          = model[8]
    slip          = slip.reshape(1,1)#1D to 2D array
    # strike_slip   = slip*np.cos(radians(rake))
    # dip_slip      = slip*np.sin(radians(rake))
    
    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    #Global parameters
    log_posterior_value = 0
    sigma_index     = 9#sigma parmeters begin from index 9

    #first, we need check if the fault geometry is reasonable
    #e.g, the top edge of the fault plane can not be beyond the Earth's surface,
    # pdb.set_trace()
    dh = 0.5*width*np.sin(radians(dip))
    if dh > centri_depth:
        log_posterior_value = -9e15
        return log_posterior_value # this geometry is not reasonable, return this value and end function       
    
    else: #otherwise, we can model the fault geometry
        p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source(x_east,y_north,centri_depth,strike,dip,length,width)
        #after modeling fault geometry, we can calculate the moment magnitude of the iuput source parameters
        #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate green functions
        momentmag = calc_moment_rect(trired,p,q,r,slip,velo_file_)#calculate the moment magnitude
        # pdb.set_trace()
        if momentmag < Mw_prior-1 or momentmag > Mw_prior+1:
            log_posterior_value = -9e15  
            return log_posterior_value #this magnitude is not reasonable, return this value and end function
        
        else: #otherwise, we can calculate data likeihood values of these source parameters 
            
            data = data_use
            
            if data[0] is not None: #yes, we have insar data
                num_dataset = len(data[0]) # how many insar datasets we have
                for i in range(num_dataset):
                    data_path =  home + '/' + str(data[0][i])
                    
                    InSARdata  =  get_InSAR_LOS_data(data_path)
                    InSARcoord = InSARdata[:,0:3]
                    InSARvec   = InSARdata[:,3:6]
                    InSARlos   = InSARdata[:,6]
                
                    numdata    = InSARdata.shape[0]
                
                    sigma      = 10**model[sigma_index]

                    sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
                    
                    #if the data convariance matrix is availuable
                    if data_cov[0] is not None:
                        #read InSAR data covariance matrix, *.npy
                        cov_path = home + '/' + str(data_cov[0][i])
                        insar_cov = np.load(cov_path)
                    else:
                        #if covariance matrix is not set, we assign an identity matrix
                        W = np.ones(numdata)
                        insar_cov = np.diag(W)
                    #calculate data likelihood for source parameters
                    if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                        grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,0.25)
                    if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                        grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,green_store,store_id,velo_file_)  
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    # pdb.set_trace()
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,insar_cov)

                    #obtain log of posterior
                    log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

            if data[1] is not None: #yes, we have gnss data  
                num_dataset = len(data[1])
                for i in range(num_dataset):
                    data_path =  home + '/' + str(data[1][i])

                    GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path) 
                    numdata    = GNSSdisp.size      
                    
                    sigma      = 10**model[sigma_index]
                    sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again

                    #if the data convariance matrix is availuable
                    if data_cov[1] is not None:
                        #read InSAR data covariance matrix, *.npy
                        cov_path = home + '/' + str(data_cov[1][i])
                        # pdb.set_trace()
                        gnss_cov = np.load(cov_path)
                        # pdb.set_trace()
                    else:
                        #if covariance matrix is not set, we assign an identity matrix
                        W = np.ones(numdata)
                        gnss_cov = np.diag(W)
                    # pdb.set_trace()
                    #calculate data likelihood for source parameters
                    if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                        grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake,nu)
                    if green_flag == 2:
                        grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape

                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,gnss_cov)

                    #obtain log of posterior
                    log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value
            if data[2] is not None: #yes, we have levelling data  
                num_dataset = len(data[2])
                for i in range(num_dataset):
                    data_path =  home + '/' + str(data[2][i]) 

                    Levelcoord,Leveldisp = get_static_level(data_path)
                    numdata     = Leveldisp.size
     
                    sigma       = model[sigma_index]
                    sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again 

                   #if the data convariance matrix is availuable
                    if data_cov[1] is not None:
                        #read InSAR data covariance matrix, *.npy
                        cov_path = home + '/' + str(data_cov[1][i])
                        level_cov = np.load(cov_path)
                    else:
                        #if covariance matrix is not set, we assign an identity matrix
                        W = np.ones(numdata)
                        level_cov = np.diag(W)
                    #calculate data likelihood for source parameters
                    if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                        grn,datavec = grn_fun_level_rect_cutde(Levelcoord,Leveldisp,trired,p,q,r,rake,nu)
                    if green_flag == 2:
                        grn,datavec = grn_fun_level_rect_store(Levelcoord,Leveldisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                     
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,level_cov)

                    #obtain log of posterior
                    log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value                   
    # pdb.set_trace()
    pdf = np.float64(log_posterior_value)
    return pdf


def posterior_single_quadrilateral_source(model, home, data_use, data_cov, Mw_prior, green_flag, green_store, store_id, nu, velo_file):
    '''
    This designs a posterior function for source parameters of a single quadrilateral source,
    decomposed into two triangular patches (ABC and ACD).

    The quadrilateral fault plane is defined by two intersecting diagonals at point K.
    - Diagonal AC lies along the strike direction
    - Diagonal BD lies along the dip direction

    IN:
        model: source parameters of a quadrilateral source
               model[0]  = x_east        (km)
               model[1]  = y_north       (km)
               model[2]  = centri_depth  (km)
               model[3]  = strike        (degree)
               model[4]  = dip           (degree)
               model[5]  = length        (km)
               model[6]  = width         (km)
               model[7]  = lambda1       (ratio KA/length, 0~1)
               model[8]  = lambda2       (ratio KB/width, 0~1)
               model[9]  = rake          (degree)
               model[10] = slip          (m)
               model[11:] = sigma parameters for each dataset
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag: decide which way to calculate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio
        velo_file: the velocity structure file
    OUT:
        a value of the posterior function for source parameters given observations
    '''
    from foward_model import grn_fun_InSAR_tri_cutde
    from foward_model import grn_fun_InSAR_tri_store

    from foward_model import grn_fun_GNSS_tri_cutde
    from foward_model import grn_fun_GNSS_tri_store

    from foward_model import grn_fun_level_tri_cutde
    from foward_model import grn_fun_level_tri_store

    from geometry import makemesh_quadrilateral_source

    from math import radians
    import math
    import numpy as np
    import pdb

    # get source parameters of a quadrilateral fault plane
    x_east       = model[0]
    y_north      = model[1]
    centri_depth = model[2]
    strike       = model[3]
    dip          = model[4]
    length       = model[5]
    width        = model[6]
    lambda1      = model[7]
    lambda2      = model[8]
    rake         = model[9]   # unit is degree
    slip         = model[10]
    slip         = slip.reshape(1, 1)  # 1D to 2D array

    if velo_file is None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file

    # Global parameters
    log_posterior_value = 0
    sigma_index = 11  # sigma parameters begin from index 11

    # first, we need check if the fault geometry is reasonable
    # the topmost point D must not be above the Earth's surface
    # D is at (1-lambda2)*width along up-dip from K
    dh = (1.0 - lambda2) * width * np.sin(radians(dip))
    if dh > centri_depth:
        log_posterior_value = -9e15
        return log_posterior_value  # this geometry is not reasonable

    else:  # otherwise, we can model the fault geometry
        p, q, r, trired, xfau, yfau, zfau = makemesh_quadrilateral_source(
            x_east, y_north, centri_depth, strike, dip, length, width, lambda1, lambda2
        )
        numpar = trired.shape[0]  # number of triangular patches

        # reject degenerate triangles (lambda2 near 0 or 1 causes zero-area triangles,
        # which would produce NaN in Green's function and crash the SVD)
        A_ = np.array([p[0, 0], q[0, 0], r[0, 0]])
        B_ = np.array([p[1, 0], q[1, 0], r[1, 0]])
        C_ = np.array([p[2, 0], q[2, 0], r[2, 0]])
        D_ = np.array([p[3, 0], q[3, 0], r[3, 0]])
        area_abc = 0.5 * np.linalg.norm(np.cross(B_ - A_, C_ - A_))
        area_acd = 0.5 * np.linalg.norm(np.cross(C_ - A_, D_ - A_))
        if area_abc < 1e-6 or area_acd < 1e-6:
            log_posterior_value = -9e15
            return log_posterior_value  # degenerate triangle, reject

        # after modeling fault geometry, we can calculate the moment magnitude
        # if the moment magnitude is much deviated from the prior Mw,
        # we don't need to further calculate green functions
        # expand slip to match number of triangular patches for moment calculation
        slip_expanded = np.tile(slip, (numpar, 1))
        momentmag = calc_moment(trired, p, q, r, slip_expanded, velo_file_)

        if momentmag < Mw_prior - 1 or momentmag > Mw_prior + 1:
            log_posterior_value = -9e15
            return log_posterior_value  # this magnitude is not reasonable

        else:  # otherwise, we can calculate data likelihood values
            data = data_use

            if data[0] is not None:  # yes, we have insar data
                num_dataset = len(data[0])  # how many insar datasets we have
                for i in range(num_dataset):
                    data_path = home + '/' + str(data[0][i])

                    InSARdata  = get_InSAR_LOS_data(data_path)
                    InSARcoord = InSARdata[:, 0:3]
                    InSARvec   = InSARdata[:, 3:6]
                    InSARlos   = InSARdata[:, 6]

                    numdata    = InSARdata.shape[0]

                    sigma      = 10**model[sigma_index]
                    sigma_index = sigma_index + 1  # once loops a dataset, increase the index

                    # if the data covariance matrix is available
                    if data_cov[0] is not None:
                        cov_path = home + '/' + str(data_cov[0][i])
                        insar_cov = np.load(cov_path)
                    else:
                        W = np.ones(numdata)
                        insar_cov = np.diag(W)

                    # calculate data likelihood using triangular Green's functions
                    if green_flag == 1:
                        grn, datavec = grn_fun_InSAR_tri_cutde(InSARcoord, InSARvec, InSARlos, trired, p, q, r, rake, 0.25)
                    if green_flag == 2:
                        grn, datavec = grn_fun_InSAR_tri_store(InSARcoord, InSARvec, InSARlos, trired, p, q, r, rake, green_store, store_id, velo_file_)

                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    # triangular Green's: 2*numpar columns
                    # columns 0:numpar are rake-parallel (one per triangle)
                    # columns numpar: are rake-perpendicular
                    grn_ = grn[:, 0:numpar]  # (n_data, numpar)

                    # all triangles share the same slip and rake (slip_expanded defined above)

                    objfnllikeli, resdata = likelinew(slip_expanded, grn_, datavec, insar_cov)

                    # obtain log of posterior
                    log_value = -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

            if data[1] is not None:  # yes, we have gnss data
                num_dataset = len(data[1])
                for i in range(num_dataset):
                    data_path = home + '/' + str(data[1][i])

                    GNSScoord, GNSSdisp = get_static_GNSS_disp(data_path)
                    numdata    = GNSSdisp.size

                    sigma      = 10**model[sigma_index]
                    sigma_index = sigma_index + 1  # once loops a dataset, increase the index

                    # if the data covariance matrix is available
                    if data_cov[1] is not None:
                        cov_path = home + '/' + str(data_cov[1][i])
                        gnss_cov = np.load(cov_path)
                    else:
                        W = np.ones(numdata)
                        gnss_cov = np.diag(W)

                    # calculate data likelihood using triangular Green's functions
                    if green_flag == 1:
                        grn, datavec = grn_fun_GNSS_tri_cutde(GNSScoord, GNSSdisp, trired, p, q, r, rake, nu)
                    if green_flag == 2:
                        grn, datavec = grn_fun_GNSS_tri_store(GNSScoord, GNSSdisp, trired, p, q, r, rake, green_store, store_id, velo_file_)

                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    # triangular Green's: 2*numpar columns, first numpar = rake-parallel
                    grn_ = grn[:, 0:numpar]  # (n_data, numpar)

                    # all triangles share the same slip and rake (slip_expanded defined above)

                    objfnllikeli, resdata = likelinew(slip_expanded, grn_, datavec, gnss_cov)

                    # obtain log of posterior
                    log_value = -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

            if data[2] is not None:  # yes, we have levelling data
                num_dataset = len(data[2])
                for i in range(num_dataset):
                    data_path = home + '/' + str(data[2][i])

                    Levelcoord, Leveldisp = get_static_level(data_path)
                    numdata     = Leveldisp.size

                    sigma       = model[sigma_index]
                    sigma_index = sigma_index + 1  # once loops a dataset, increase the index

                    # if the data covariance matrix is available
                    if data_cov[2] is not None:
                        cov_path = home + '/' + str(data_cov[1][i])
                        level_cov = np.load(cov_path)
                    else:
                        W = np.ones(numdata)
                        level_cov = np.diag(W)

                    # calculate data likelihood using triangular Green's functions
                    if green_flag == 1:
                        grn, datavec = grn_fun_level_tri_cutde(Levelcoord, Leveldisp, trired, p, q, r, rake, nu)
                    if green_flag == 2:
                        grn, datavec = grn_fun_level_tri_store(Levelcoord, Leveldisp, trired, p, q, r, rake, green_store, store_id, velo_file_)

                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    # triangular Green's: 2*numpar columns, first numpar = rake-parallel
                    grn_ = grn[:, 0:numpar]  # (n_data, numpar)

                    # all triangles share the same slip and rake (slip_expanded defined above)

                    objfnllikeli, resdata = likelinew(slip_expanded, grn_, datavec, level_cov)

                    # obtain log of posterior
                    log_value = -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

    pdf = np.float64(log_posterior_value)
    return pdf


def posterior_single_rhombus_source(model, home, data_use, data_cov, Mw_prior, green_flag, green_store, store_id, nu, velo_file):
    '''
    This designs a posterior function for source parameters of a single rhombus source,
    decomposed into two triangular patches (ACD and ABC).

    The rhombus fault plane is symmetric about its two diagonals AC and BD, which are
    perpendicular to each other, intersect at point K and bisect each other
    (KA = KC, KB = KD).
    - Diagonal AC lies on the fault plane and forms an angle theta with the strike
      direction; theta is measured counter-clockwise from the strike direction to the
      AC direction as viewed from the hanging wall toward the footwall
      (0 deg = AC along strike, 90 deg = AC perpendicular to strike and along up-dip,
      180 deg = AC opposite to strike, negative theta = clockwise rotation).
      Its length is length_ac = length_bd + delta_l with delta_l >= 0 (AC >= BD).
    - Diagonal BD is perpendicular to AC on the fault plane, with length length_bd
      (B is down-dip and D is up-dip when theta = 0).

    IN:
        model: source parameters of a rhombus source
               model[0]  = x_east        (km)
               model[1]  = y_north       (km)
               model[2]  = centri_depth  (km)
               model[3]  = strike        (degree)
               model[4]  = dip           (degree)
               model[5]  = length_bd     (km), length of diagonal BD
               model[6]  = delta_l       (km), non-negative increment,
                             length of AC = length_bd + delta_l
               model[7]  = theta         (degree), angle from strike direction
                             to AC direction on the fault plane
               model[8]  = rake          (degree)
               model[9]  = slip          (m)
               model[10:] = sigma parameters for each dataset
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag: decide which way to calculate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio
        velo_file: the velocity structure file
    OUT:
        a value of the posterior function for source parameters given observations
    '''
    from foward_model import grn_fun_InSAR_tri_cutde
    from foward_model import grn_fun_InSAR_tri_store

    from foward_model import grn_fun_GNSS_tri_cutde
    from foward_model import grn_fun_GNSS_tri_store

    from foward_model import grn_fun_level_tri_cutde
    from foward_model import grn_fun_level_tri_store

    from geometry import makemesh_rhombus_source

    from math import radians
    import math
    import numpy as np
    import pdb

    # get source parameters of a rhombus fault plane
    x_east       = model[0]
    y_north      = model[1]
    centri_depth = model[2]
    strike       = model[3]
    dip          = model[4]
    length_bd    = model[5]
    delta_l      = model[6]
    theta        = model[7]
    rake         = model[8]   # unit is degree
    slip         = model[9]
    slip         = slip.reshape(1, 1)  # 1D to 2D array

    if velo_file is None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file

    # Global parameters
    log_posterior_value = 0
    sigma_index = 10  # sigma parameters begin from index 10

    # first, we need check if the fault geometry is reasonable
    # diagonal BD must be positive, and AC must be longer than or equal to BD
    if length_bd <= 0 or delta_l < 0:
        log_posterior_value = -9e15
        return log_posterior_value  # this geometry is not reasonable, return this value and end function

    # the topmost vertex must not be above the Earth's surface;
    # A and C deviate from K in depth by 0.5*length_ac*|sin(theta)|*sin(dip),
    # B and D deviate from K in depth by 0.5*length_bd*|cos(theta)|*sin(dip)
    length_ac = length_bd + delta_l
    dh = 0.5*np.sin(radians(dip))*max(length_ac*np.abs(np.sin(radians(theta))),
                                      length_bd*np.abs(np.cos(radians(theta))))
    if dh > centri_depth:
        log_posterior_value = -9e15
        return log_posterior_value  # this geometry is not reasonable, return this value and end function

    else:  # otherwise, we can model the fault geometry
        p, q, r, trired, xfau, yfau, zfau = makemesh_rhombus_source(
            x_east, y_north, centri_depth, strike, dip, length_bd, delta_l, theta
        )
        numpar = trired.shape[0]  # number of triangular patches (2)

        # reject degenerate rhombus: both triangles (ACD and ABC) share the
        # same area, 0.25*length_ac*length_bd, which must not be too small,
        # otherwise Green's function becomes NaN and crashes the SVD
        area_tri = 0.25 * length_ac * length_bd
        if area_tri < 1e-6:
            log_posterior_value = -9e15
            return log_posterior_value  # degenerate triangle, reject

        # after modeling fault geometry, we can calculate the moment magnitude
        # if the moment magnitude is much deviated from the prior Mw,
        # we don't need to further calculate green functions
        # expand slip to match number of triangular patches for moment calculation
        slip_expanded = np.tile(slip, (numpar, 1))
        momentmag = calc_moment(trired, p, q, r, slip_expanded, velo_file_)

        if momentmag < Mw_prior - 1 or momentmag > Mw_prior + 1:
            log_posterior_value = -9e15
            return log_posterior_value  # this magnitude is not reasonable

        else:  # otherwise, we can calculate data likelihood values
            data = data_use

            if data[0] is not None:  # yes, we have insar data
                num_dataset = len(data[0])  # how many insar datasets we have
                for i in range(num_dataset):
                    data_path = home + '/' + str(data[0][i])

                    InSARdata  = get_InSAR_LOS_data(data_path)
                    InSARcoord = InSARdata[:, 0:3]
                    InSARvec   = InSARdata[:, 3:6]
                    InSARlos   = InSARdata[:, 6]

                    numdata    = InSARdata.shape[0]

                    sigma      = 10**model[sigma_index]
                    sigma_index = sigma_index + 1  # once loops a dataset, increase the index

                    # if the data covariance matrix is available
                    if data_cov[0] is not None:
                        cov_path = home + '/' + str(data_cov[0][i])
                        insar_cov = np.load(cov_path)
                    else:
                        W = np.ones(numdata)
                        insar_cov = np.diag(W)

                    # calculate data likelihood using triangular Green's functions
                    if green_flag == 1:
                        grn, datavec = grn_fun_InSAR_tri_cutde(InSARcoord, InSARvec, InSARlos, trired, p, q, r, rake, 0.25)
                    if green_flag == 2:
                        grn, datavec = grn_fun_InSAR_tri_store(InSARcoord, InSARvec, InSARlos, trired, p, q, r, rake, green_store, store_id, velo_file_)

                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    # triangular Green's: 2*numpar columns
                    # columns 0:numpar are rake-parallel (one per triangle)
                    # columns numpar: are rake-perpendicular
                    grn_ = grn[:, 0:numpar]  # (n_data, numpar)

                    # all triangles share the same slip and rake (slip_expanded defined above)

                    objfnllikeli, resdata = likelinew(slip_expanded, grn_, datavec, insar_cov)

                    # obtain log of posterior
                    log_value = -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

            if data[1] is not None:  # yes, we have gnss data
                num_dataset = len(data[1])
                for i in range(num_dataset):
                    data_path = home + '/' + str(data[1][i])

                    GNSScoord, GNSSdisp = get_static_GNSS_disp(data_path)
                    numdata    = GNSSdisp.size

                    sigma      = 10**model[sigma_index]
                    sigma_index = sigma_index + 1  # once loops a dataset, increase the index

                    # if the data covariance matrix is available
                    if data_cov[1] is not None:
                        cov_path = home + '/' + str(data_cov[1][i])
                        gnss_cov = np.load(cov_path)
                    else:
                        W = np.ones(numdata)
                        gnss_cov = np.diag(W)

                    # calculate data likelihood using triangular Green's functions
                    if green_flag == 1:
                        grn, datavec = grn_fun_GNSS_tri_cutde(GNSScoord, GNSSdisp, trired, p, q, r, rake, nu)
                    if green_flag == 2:
                        grn, datavec = grn_fun_GNSS_tri_store(GNSScoord, GNSSdisp, trired, p, q, r, rake, green_store, store_id, velo_file_)

                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    # triangular Green's: 2*numpar columns, first numpar = rake-parallel
                    grn_ = grn[:, 0:numpar]  # (n_data, numpar)

                    # all triangles share the same slip and rake (slip_expanded defined above)

                    objfnllikeli, resdata = likelinew(slip_expanded, grn_, datavec, gnss_cov)

                    # obtain log of posterior
                    log_value = -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

            if data[2] is not None:  # yes, we have levelling data
                num_dataset = len(data[2])
                for i in range(num_dataset):
                    data_path = home + '/' + str(data[2][i])

                    Levelcoord, Leveldisp = get_static_level(data_path)
                    numdata     = Leveldisp.size

                    sigma       = model[sigma_index]
                    sigma_index = sigma_index + 1  # once loops a dataset, increase the index

                    # if the data covariance matrix is available
                    if data_cov[2] is not None:
                        cov_path = home + '/' + str(data_cov[2][i])
                        level_cov = np.load(cov_path)
                    else:
                        W = np.ones(numdata)
                        level_cov = np.diag(W)

                    # calculate data likelihood using triangular Green's functions
                    if green_flag == 1:
                        grn, datavec = grn_fun_level_tri_cutde(Levelcoord, Leveldisp, trired, p, q, r, rake, nu)
                    if green_flag == 2:
                        grn, datavec = grn_fun_level_tri_store(Levelcoord, Leveldisp, trired, p, q, r, rake, green_store, store_id, velo_file_)

                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    # triangular Green's: 2*numpar columns, first numpar = rake-parallel
                    grn_ = grn[:, 0:numpar]  # (n_data, numpar)

                    # all triangles share the same slip and rake (slip_expanded defined above)

                    objfnllikeli, resdata = likelinew(slip_expanded, grn_, datavec, level_cov)

                    # obtain log of posterior
                    log_value = -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

    pdf = np.float64(log_posterior_value)
    return pdf


def posterior_single_rectangular_source_sd(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file):

    '''
    This designs a posterior function for source parameters of a single rectangular source,
    where the uniform slip parameters (strike-slip and dip-slip) are analytically integrated
    (solved via least squares). The rake angle and slip magnitude are NOT sampled; instead
    two orthogonal slip components are determined analytically given the geometry parameters.

    Reference: Equation (5) in the main text and Text S1 (Equations S16-S21) in the SI.

    IN:
        model: geometry parameters [x_east, y_north, centri_depth, strike, dip, length, width]
               (7 parameters — rake and slip are analytically solved via two orthogonal components)
        home: Home directory
        data_use: filenames of datasets
        data_cov: data covariance matrix files
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio
        velo_file: the velocity structure file
    OUT:
        a value of the posterior function for source parameters given observations
    '''
    from foward_model import grn_fun_InSAR_rect_cutde
    from foward_model import grn_fun_InSAR_rect_store

    from foward_model import grn_fun_GNSS_rect_cutde
    from foward_model import grn_fun_GNSS_rect_store

    from foward_model import grn_fun_level_rect_cutde
    from foward_model import grn_fun_level_rect_store

    from geometry import makemesh_rectangular_source

    from math import radians
    import math
    import numpy as np
    import pdb


    # get source parameters of a rectangular fault plane (7 geometry parameters — NO rake, NO slip)
    x_east        = model[0]
    y_north       = model[1]
    centri_depth  = model[2]
    strike        = model[3]
    dip           = model[4]
    length        = model[5]
    width         = model[6]

    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    #Global parameters
    log_posterior_value = 0
    sigma_index     = 7 #sigma parmeters begin from index 7 (after 7 geometry parameters)

    #first, we need check if the fault geometry is reasonable
    #e.g, the top edge of the fault plane can not be beyond the Earth's surface,
    dh = 0.5*width*np.sin(radians(dip))
    if dh > centri_depth:
        log_posterior_value = -9e15
        return log_posterior_value # this geometry is not reasonable, return this value and end function

    #otherwise, we can model the fault geometry
    p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source(x_east,y_north,centri_depth,strike,dip,length,width)

    # below, we assemble the combined vector of all data sets and the combined matrix of Green's functions
    # initialize empty vectors
    d_com = np.empty((0, 1))
    G_com = np.empty((0, 0))

    # We call Green's functions with rake=0 to obtain the two orthogonal slip components:
    #   grn[:,0] = unit strike-slip response  (s_s)
    #   grn[:,1] = unit dip-slip response     (s_d)
    # These two columns form the design matrix for analytically solving both slip components.
    rake_call = 0

    data = data_use

    if data[0] is not None: #yes, we have insar data
        num_dataset = len(data[0]) # how many insar datasets we have
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[0][i])

            InSARdata  =  get_InSAR_LOS_data(data_path)
            InSARcoord = InSARdata[:,0:3]
            InSARvec   = InSARdata[:,3:6]
            InSARlos   = InSARdata[:,6]

            numdata    = InSARdata.shape[0]

            # sigma      = 10**model[sigma_index]
            sigma      = 0.01**2 # this for insar test
            sigma_s    = sigma**0.5

            sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again

            #if the data convariance matrix is availuable
            if data_cov[0] is not None:
                #read InSAR data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[0][i])
                insar_cov = np.load(cov_path)
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                insar_cov = np.diag(W)

            #calculate data vector and Green's functions for each data set
            # rake=0 -> grn[:,0] = strike-slip, grn[:,1] = dip-slip
            if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake_call,0.25)
            if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake_call,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0

            #keep both strike-slip and dip-slip columns (2 columns for 2 orthogonal slip components)
            grn_ = grn[:,0:2]

            #assemble G and d
            # Cholesky decomposition: C = K × Kᵀ
            K  = np.linalg.cholesky(insar_cov)
            K_ = sigma_s*K
            W  = np.linalg.inv(K_)#1/sigma_s*inv(K)

            Wd = W @ datavec
            WG = W @ grn_

            #combine
            if d_com.size == 0:
                d_com = Wd
            else:
                d_com = np.vstack((d_com,Wd))

            if G_com.size == 0:
                G_com = WG
            else:
                G_com = np.vstack((G_com,WG))
            # compute the posterior for the sigma parameters and the data covariance matrix,i.e., yita function
            # we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            log_posterior_value = log_posterior_value + log_value

    if data[1] is not None: #yes, we have gnss data
        num_dataset = len(data[1])
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[1][i])

            GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path)
            numdata    = GNSSdisp.size

            # sigma       = 10**model[sigma_index]
            sigma      = 0.005**2 # this for insar test
            sigma_s     = sigma**0.5
            
            sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again
            #if the data convariance matrix is availuable
            if data_cov[1] is not None:
                #read GNSS data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[1][i])
                gnss_cov = np.load(cov_path)
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                gnss_cov = np.diag(W)

            #calculate data vector and Green's functions for each data set
            # rake=0 -> grn[:,0] = strike-slip, grn[:,1] = dip-slip
            if green_flag == 1: #use cutde calculating Green's function for triangular dislocation elements
                grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake_call,nu)
            if green_flag == 2:
                grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake_call,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0

            #keep both strike-slip and dip-slip columns (2 columns for 2 orthogonal slip components)
            grn_ = grn[:,0:2]

            # assemble G and d
            # Cholesky decomposition: C = K × Kᵀ
            K  = np.linalg.cholesky(gnss_cov)
            K_ = sigma_s * K
            W  = np.linalg.inv(K_)

            Wd = W @ datavec
            WG = W @ grn_

            #combine
            if d_com.size == 0:
                d_com = Wd
            else:
                d_com = np.vstack((d_com,Wd))

            if G_com.size == 0:
                G_com = WG
            else:
                G_com = np.vstack((G_com,WG))

            # compute the posterior for the sigma parameters and the data covariance matrix
            #  we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            log_posterior_value = log_posterior_value + log_value


    if data[2] is not None: #yes, we have levelling data
        num_dataset = len(data[2])
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[2][i])

            Levelcoord,Leveldisp = get_static_level(data_path)
            numdata     = Leveldisp.size

            sigma       = model[sigma_index]
            sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again
            sigma_s     = sigma**0.5

            #if the data convariance matrix is availuable
            if data_cov[2] is not None:
                #read data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[2][i])
                level_cov = np.load(cov_path)
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                level_cov = np.diag(W)

            #calculate data vector and Green's functions for each data set
            # rake=0 -> grn[:,0] = strike-slip, grn[:,1] = dip-slip
            if green_flag == 1: #use cutde calculating Green's function for triangular dislocation elements
                    grn,datavec = grn_fun_level_rect_cutde(Levelcoord,Leveldisp,trired,p,q,r,rake_call,nu)
            if green_flag == 2:
                grn,datavec = grn_fun_level_rect_store(Levelcoord,Leveldisp,trired,p,q,r,rake_call,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0

            #keep both strike-slip and dip-slip columns (2 columns for 2 orthogonal slip components)
            grn_ = grn[:,0:2]

            # assemble G and d
            # Cholesky decomposition: C = K × Kᵀ
            K  = np.linalg.cholesky(level_cov)
            K_ = sigma_s*K
            W  = np.linalg.inv(K_)

            Wd = W @ datavec
            WG = W @ grn_

            #combine
            if d_com.size == 0:
                d_com = Wd
            else:
                d_com = np.vstack((d_com,Wd))

            if G_com.size == 0:
                G_com = WG
            else:
                G_com = np.vstack((G_com,WG))
            # compute the posterior for the sigma parameters and the data covariance matrix
            #  we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            log_posterior_value = log_posterior_value + log_value

    # Check if we have any data
    if G_com.size == 0 or d_com.size == 0:
        log_posterior_value = -9e15
        return log_posterior_value

    #now, we can get the least squares estimator of the two uniform slip components
    #H = 2: m = [strike_slip, dip_slip]^T
    m, residuals, rank, s = solve_least_squares(G_com, d_com)
    

    # reject condition 1: NaN check
    if np.isnan(m).any() or np.isnan(residuals).any() or np.isnan(G_com).any():
        log_posterior_value = -9e15
        return log_posterior_value

    # reject condition 2:
    #compute total slip magnitude from the two orthogonal components
    slip_total = np.sqrt(m[0]**2 + m[1]**2)
    #if the estimated total slip is negative (unphysical), reject
    if slip_total < 0:
        log_posterior_value = -9e15
        return log_posterior_value

    # reject condition 3:
    #after estimating slip components, we can calculate the moment magnitude of the source parameters
    #if the moment magnitude is much deviated from the prior Mw, we don't need to further calculate pdf
    # supply the total slip magnitude (uniform over all TDEs) for moment calculation
    slip_for_moment = np.full((trired.shape[0], 1), slip_total)
    momentmag = calc_moment_rect(trired,p,q,r,slip_for_moment,velo_file_)#calculate the moment magnitude
    if momentmag < Mw_prior-1 or momentmag > Mw_prior+1:
        log_posterior_value = -9e15
        return log_posterior_value #this magnitude is not reasonable, return this value and end function

    # if pass the reject conditions, we can compute log of posterior

    GtG = G_com.T @ G_com
    H = 2 # number of slip parameters (strike-slip and dip-slip)

    try:
        # Cholesky decomposition: A = LLᵀ
        # log[det(A)] = 2 * sum(log(diag(L)))
        log_det_GtG = 2*np.sum(np.log10(np.diag(np.linalg.cholesky(GtG))))
    except:
        #print("Matrix of GtG is not positive definite")
        log_posterior_value = -9e15
    else:
        A1 = -0.5*log_det_GtG  # -1/2 * log|GᵀG|  [determinant term from slip marginalization, Eq. S20]
        A3 = -0.5*residuals[0]*np.log10(math.exp(1))  # -1/2 * U_min  [minimum residual term]
        C  =  H*np.log10(2*math.pi)  # H/2 * log(2π)  [constant from Gaussian integral, Eq. S19]

        log_posterior_value = A1 + A3 + C + log_posterior_value  # the complete posterior

    pdf = np.float64(log_posterior_value)
    return pdf


def posterior_single_rectangular_source_sd_td(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file):

    '''
    This designs a posterior function for source parameters of a single rectangular source
    under the TIME-DEPENDENT formulation: each geodetic dataset is assigned its own pair of
    uniform slip parameters (strike-slip and dip-slip), independently solved via least squares.

    This accounts for the fact that different datasets integrate different amounts of early
    afterslip due to their distinct temporal coverage windows.

    Reference: Equation (6) in the main text and Text S2 (Equations S22-S40) in the SI.

    IN:
        model: geometry parameters [x_east, y_north, centri_depth, strike, dip, length, width]
               (7 parameters — rake and slip are analytically solved per dataset)
        home: Home directory
        data_use: filenames of datasets
        data_cov: data covariance matrix files
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio
        velo_file: the velocity structure file
    OUT:
        a value of the posterior function for source parameters given observations
    '''
    from foward_model import grn_fun_InSAR_rect_cutde
    from foward_model import grn_fun_InSAR_rect_store

    from foward_model import grn_fun_GNSS_rect_cutde
    from foward_model import grn_fun_GNSS_rect_store

    from foward_model import grn_fun_level_rect_cutde
    from foward_model import grn_fun_level_rect_store

    from geometry import makemesh_rectangular_source

    from math import radians
    import math
    import numpy as np
    import pdb


    # shared parameters
    strike         = model[0]
    dip            = model[1]
    # fault parameters for the data set 1
    x_east         = model[2]
    y_north        = model[3]
    centri_depth   = model[4]
    length         = model[5]
    width          = model[6]

    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    #Global parameters
    log_posterior_value = 0
    sigma_index     = 2+5*len(data_use) #sigma parmeters begin from index 7 (after 7 geometry parameters)
    



    # We call Green's functions with rake=0 to obtain the two orthogonal slip components:
    #   grn[:,0] = unit strike-slip response  (s_s)
    #   grn[:,1] = unit dip-slip response     (s_d)
    rake_call = 0

    # For the time-dependent formulation, each dataset is processed INDEPENDENTLY.
    # Each dataset i has its own slip m_i = [s_s_i, s_d_i]^T, and contributes:
    #   log P_i = -N_i/2·log(2πσ_i) - Σlog(diag(K_i)) - ½log|G_iᵀG_i| - ½U_min_i + H_i·log(2π)
    # where H_i = 2 (strike-slip + dip-slip).

    data = data_use
    H_per_dataset = 2  # number of slip parameters per dataset
    dataset_count = 0  # track how many datasets were processed
    
    any_moment_ok  = False  # at least one dataset passes the Mw prior check
    
    if data[0] is not None: #yes, we have insar data
        num_dataset = len(data[0]) # how many insar datasets we have
        for i in range(num_dataset):
            #get the time-dependent fault parameters for this dataset
            if dataset_count == 0:
                x_east_i        = x_east
                y_north_i       = y_north
                centri_depth_i  = centri_depth
                length_i        = length
                width_i         = width

            else:
                delta_u_i = model[dataset_count*4+3]
                delta_v_i = model[dataset_count*4+4]
                length_i  = model[dataset_count*4+5]
                width_i  = model[dataset_count*4+6]

                x_east_i, y_north_i, centri_depth_i = compute_new_fault_center(
                    strike_deg=strike,
                    dip_deg=dip,
                    x_km=x_east,
                    y_km=y_north,
                    z_km=centri_depth,
                    delta_u_km=delta_u_i,
                    delta_v_km=delta_v_i,
                    )
            
            #we need check if the fault geometry is reasonable
            #e.g, the top edge of the fault plane can not be beyond the Earth's surface,
            dh = 0.5*width_i*np.sin(radians(dip))
            if dh > centri_depth_i:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function

            #otherwise, we can model the fault geometry
            p_i,q_i,r_i,trired_i,xfau,yfau,zfau = makemesh_rectangular_source(x_east_i,y_north_i,centri_depth_i,strike,dip,length_i,width_i)
            
            #read data
            data_path =  home + '/' + str(data[0][i])

            InSARdata  =  get_InSAR_LOS_data(data_path)
            InSARcoord = InSARdata[:,0:3]
            InSARvec   = InSARdata[:,3:6]
            InSARlos   = InSARdata[:,6]

            numdata    = InSARdata.shape[0]

            # sigma      = 10**model[sigma_index]
            sigma      = 0.01**2
            sigma_s    = sigma**0.5

            sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
            
            
            #if the data convariance matrix is availuable
            if data_cov[0] is not None:
                cov_path = home + '/' + str(data_cov[0][i])
                insar_cov = np.load(cov_path)
            else:
                W = np.ones(numdata)
                insar_cov = np.diag(W)

            #calculate data vector and Green's functions
            # rake=0 -> grn[:,0] = strike-slip, grn[:,1] = dip-slip
            if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired_i,p_i,q_i,r_i,rake_call,0.25)
            if green_flag == 2:#calling Green's function store
                grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired_i,p_i,q_i,r_i,rake_call,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0
            
            #keep both strike-slip and dip-slip columns
            G_i = grn[:,0:2]
            d_i = datavec

            # ---------- process this dataset independently ----------
            # Cholesky decomposition: C = K × Kᵀ
            K  = np.linalg.cholesky(insar_cov)
            K_ = sigma_s*K
            W  = np.linalg.inv(K_)#1/sigma_s*inv(K)

            Wd = W @ d_i
            WG = W @ G_i

            # solve for slip of this dataset independently
            m_i, residuals_i, rank_i, s_i = solve_least_squares(WG, Wd)
            # print(m_i)
            slip_total_i = np.sqrt(m_i[0]**2 + m_i[1]**2)
            # reject condition 1: NaN check
            if np.isnan(m_i).any() or np.isnan(residuals_i).any() or np.isnan(WG).any():
                log_posterior_value = -9e15
                return log_posterior_value

            # reject condition 2: moment magnitude check for this dataset
            slip_for_moment_i = np.full((trired_i.shape[0], 1), slip_total_i)
            momentmag_i = calc_moment_rect(trired_i,p_i,q_i,r_i,slip_for_moment_i,velo_file_)
            if momentmag_i >= Mw_prior-1 and momentmag_i <= Mw_prior+1:
                any_moment_ok = True

            # compute log posterior contribution for this dataset
            GtG_i = WG.T @ WG
            try:
                log_det_GtG_i = 2*np.sum(np.log10(np.diag(np.linalg.cholesky(GtG_i))))
            except:
                log_posterior_value = -9e15
                return log_posterior_value

            # per-dataset sigma normalization term
            log_sigma_term = -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            # determinant term from slip marginalization
            A1_i = -0.5*log_det_GtG_i
            # minimum residual term
            A3_i = -0.5*residuals_i[0]*np.log10(math.exp(1))
            # constant from Gaussian integral
            C_i  = np.log10(2*math.pi)

            log_posterior_value = log_posterior_value + log_sigma_term + A1_i + A3_i + C_i
            dataset_count = dataset_count + 1

    if data[1] is not None: #yes, we have gnss data
        num_dataset = len(data[1])
        for i in range(num_dataset):
            #get the time-dependent fault parameters for this dataset
            # pdb.set_trace()
            if dataset_count == 0:
                x_east_i        = x_east
                y_north_i       = y_north
                centri_depth_i  = centri_depth
                length_i        = length
                width_i         = width

            else:
                delta_u_i = model[dataset_count*4+3]
                delta_v_i = model[dataset_count*4+4]
                length_i  = model[dataset_count*4+5]
                width_i  = model[dataset_count*4+6]

                x_east_i, y_north_i, centri_depth_i = compute_new_fault_center(
                    strike_deg=strike,
                    dip_deg=dip,
                    x_km=x_east,
                    y_km=y_north,
                    z_km=centri_depth,
                    delta_u_km=delta_u_i,
                    delta_v_km=delta_v_i,
                    )
            
            #we need check if the fault geometry is reasonable
            #e.g, the top edge of the fault plane can not be beyond the Earth's surface,
            dh = 0.5*width_i*np.sin(radians(dip))
            if dh > centri_depth_i:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function

            #otherwise, we can model the fault geometry
            p_i,q_i,r_i,trired_i,xfau,yfau,zfau = makemesh_rectangular_source(x_east_i,y_north_i,centri_depth_i,strike,dip,length_i,width_i)           
            
            #read data
            data_path =  home + '/' + str(data[1][i])

            GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path)
            numdata    = GNSSdisp.size

            # sigma       = 10**model[sigma_index]
            sigma       = 0.005**2
            sigma_s     = sigma**0.5

            sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again

            #if the data convariance matrix is availuable
            if data_cov[1] is not None:
                cov_path = home + '/' + str(data_cov[1][i])
                gnss_cov = np.load(cov_path)
            else:
                W = np.ones(numdata)
                gnss_cov = np.diag(W)

            #calculate data vector and Green's functions
            # rake=0 -> grn[:,0] = strike-slip, grn[:,1] = dip-slip
            if green_flag == 1:
                grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired_i,p_i,q_i,r_i,rake_call,nu)
            if green_flag == 2:
                grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired_i,p_i,q_i,r_i,rake_call,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0

            #keep both strike-slip and dip-slip columns
            G_i = grn[:,0:2]
            d_i = datavec

            # ---------- process this dataset independently ----------
            K  = np.linalg.cholesky(gnss_cov)
            K_ = sigma_s*K
            W  = np.linalg.inv(K_)

            Wd = W @ d_i
            WG = W @ G_i

            # solve for slip of this dataset independently
            m_i, residuals_i, rank_i, s_i = solve_least_squares(WG, Wd)
            # print(m_i)
            slip_total_i = np.sqrt(m_i[0]**2 + m_i[1]**2)

            if np.isnan(m_i).any() or np.isnan(residuals_i).any() or np.isnan(WG).any():
                log_posterior_value = -9e15
                return log_posterior_value

            slip_for_moment_i = np.full((trired_i.shape[0], 1), slip_total_i)
            momentmag_i = calc_moment_rect(trired_i,p_i,q_i,r_i,slip_for_moment_i,velo_file_)
            if momentmag_i >= Mw_prior-1 and momentmag_i <= Mw_prior+1:
                any_moment_ok = True

            GtG_i = WG.T @ WG
            try:
                log_det_GtG_i = 2*np.sum(np.log10(np.diag(np.linalg.cholesky(GtG_i))))
            except:
                log_posterior_value = -9e15
                return log_posterior_value

            log_sigma_term = -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            A1_i = -0.5*log_det_GtG_i
            A3_i = -0.5*residuals_i[0]*np.log10(math.exp(1))
            C_i  = np.log10(2*math.pi)

            log_posterior_value = log_posterior_value + log_sigma_term + A1_i + A3_i + C_i
            dataset_count = dataset_count + 1


    if data[2] is not None: #yes, we have levelling data
        num_dataset = len(data[2])
        for i in range(num_dataset):
            #get the time-dependent fault parameters for this dataset
            if dataset_count == 0:
                x_east_i        = x_east
                y_north_i       = y_north
                centri_depth_i  = centri_depth
                length_i        = length
                width_i         = width

            else:
                delta_u_i = model[dataset_count*4+3]
                delta_v_i = model[dataset_count*4+4]
                length_i  = model[dataset_count*4+5]
                width_i  = model[dataset_count*4+6]

                x_east_i, y_north_i, centri_depth_i = compute_new_fault_center(
                    strike_deg=strike,
                    dip_deg=dip,
                    x_km=x_east,
                    y_km=y_north,
                    z_km=centri_depth,
                    delta_u_km=delta_u_i,
                    delta_v_km=delta_v_i,
                    )
            
            #we need check if the fault geometry is reasonable
            #e.g, the top edge of the fault plane can not be beyond the Earth's surface,
            dh = 0.5*width_i*np.sin(radians(dip))
            if dh > centri_depth_i:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function

            #otherwise, we can model the fault geometry
            p_i,q_i,r_i,trired_i,xfau,yfau,zfau = makemesh_rectangular_source(x_east_i,y_north_i,centri_depth_i,strike,dip,length_i,width_i)            
            
            #read data
            data_path =  home + '/' + str(data[2][i])
            
            Levelcoord,Leveldisp = get_static_level(data_path)
            numdata     = Leveldisp.size

            sigma       = model[sigma_index]
            sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again
            sigma_s     = sigma**0.5

            #if the data convariance matrix is availuable
            if data_cov[2] is not None:
                cov_path = home + '/' + str(data_cov[2][i])
                level_cov = np.load(cov_path)
            else:
                W = np.ones(numdata)
                level_cov = np.diag(W)

            #calculate data vector and Green's functions
            # rake=0 -> grn[:,0] = strike-slip, grn[:,1] = dip-slip
            if green_flag == 1:
                    grn,datavec = grn_fun_level_rect_cutde(Levelcoord,Leveldisp,trired_i,p_i,q_i,r_i,rake_call,nu)
            if green_flag == 2:
                grn,datavec = grn_fun_level_rect_store(Levelcoord,Leveldisp,trired_i,p_i,q_i,r_i,rake_call,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0

            #keep both strike-slip and dip-slip columns
            G_i = grn[:,0:2]
            d_i = datavec

            # ---------- process this dataset independently ----------
            K  = np.linalg.cholesky(level_cov)
            K_ = sigma_s*K
            W  = np.linalg.inv(K_)

            Wd = W @ d_i
            WG = W @ G_i

            # solve for slip of this dataset independently
            m_i, residuals_i, rank_i, s_i = solve_least_squares(WG, Wd)
            # print(m_i)
            slip_total_i = np.sqrt(m_i[0]**2 + m_i[1]**2)
            if np.isnan(m_i).any() or np.isnan(residuals_i).any() or np.isnan(WG).any():
                log_posterior_value = -9e15
                return log_posterior_value

            slip_for_moment_i = np.full((trired_i.shape[0], 1), slip_total_i)
            momentmag_i = calc_moment_rect(trired_i,p_i,q_i,r_i,slip_for_moment_i,velo_file_)
            if momentmag_i >= Mw_prior-1 and momentmag_i <= Mw_prior+1:
                any_moment_ok = True

            GtG_i = WG.T @ WG
            try:
                log_det_GtG_i = 2*np.sum(np.log10(np.diag(np.linalg.cholesky(GtG_i))))
            except:
                log_posterior_value = -9e15
                return log_posterior_value

            log_sigma_term = -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            A1_i = -0.5*log_det_GtG_i
            A3_i = -0.5*residuals_i[0]*np.log10(math.exp(1))
            C_i  = np.log10(2*math.pi)

            log_posterior_value = log_posterior_value + log_sigma_term + A1_i + A3_i + C_i
            dataset_count = dataset_count + 1

    # Check if we processed any data
    if dataset_count == 0:
        return -9e15

    # For the time-dependent formulation, reject if NO dataset has a moment within the prior range.
    # This is more lenient than the time-invariant case because different datasets are expected
    # to capture different amounts of slip due to varying temporal coverage.
    if not any_moment_ok:
        log_posterior_value = -9e15
        return log_posterior_value

    pdf = np.float64(log_posterior_value)
    return pdf

    '''
    This designs a posterior function for source parameters of multple rectangular source
    
    IN:
        model: source parameters of a rectangular source
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio   
        numsources: how many rectangular planes
        velo_file: the velocity structure file   
    OUT:
        a value of the posterior function for source parameters given observations
    '''
    from foward_model import grn_fun_InSAR_rect_cutde
    from foward_model import grn_fun_InSAR_rect_store
 
    from foward_model import grn_fun_GNSS_rect_cutde
    from foward_model import grn_fun_GNSS_rect_store
 
    from foward_model import grn_fun_level_rect_cutde
    from foward_model import grn_fun_level_rect_store

    from geometry import makemesh_multi_rectangular_sources,makemesh_rectangular_source

    from math import radians
    import math
    import numpy as np
    import pdb


    # get model parameters that we want to get
    # a uniform rectangular fault plane has 9 parameters 
    
    # now we get parameters of the first plane 
    x_east        = model[0]
    y_north       = model[1]
    centri_depth  = model[2]
    strike        = model[3]
    dip           = model[4]
    length        = model[5]
    width         = model[6]
    rake   = model[7] #unit is degree
    # rake          = radians(rake_degree)
    slip          = model[8]
    slip          = slip.reshape(1,1)#1D to 2D array
    # strike_slip   = slip*np.cos(radians(rake))
    # dip_slip      = slip*np.sin(radians(rake))
    
    #then we add parameters of another planes
    if numsources > 1:
        for i in range(1,numsources):
            x_east  = np.append(x_east,model[0+i*9])
            y_north = np.append(y_north,model[1+i*9])
            centri_depth  = np.append(centri_depth,model[2+i*9])
            strike        = np.append(strike,model[3+i*9])
            dip           = np.append(dip,model[4+i*9])
            length        = np.append(length,model[5+i*9])
            width         = np.append(width,model[6+i*9])
            rake          = np.append(rake,model[7+i*9])#unit is degree
            slip          = np.append(slip,model[8+i*9].reshape(1,1))
    
    # pdb.set_trace()
    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    #Global parameters
    log_posterior_value = 0
    
    sigma_index     = 9*numsources #sigma parmeters begin from index 9
    
    #first, we need check if the fault geometry is reasonable
    #e.g, the top edge of the fault plane can not be beyond the Earth's surface,
    # pdb.set_trace()
    if numsources > 1:
        # over all planes
        for i in range(numsources):
            dh = 0.5*width[i]*np.sin(radians(dip[i]))
            if dh > centri_depth[i]:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function
            #we add an another condition,2025/03/26
            # if x_east[1] >  x_east[0]:
            #     log_posterior_value = -9e15
            #     return log_posterior_value # this geometry is not reasonable, return this value and end function
    else: 
        # just one plane
            dh = 0.5*width*np.sin(radians(dip))
            if dh > centri_depth:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function          

    # else: #otherwise, we can model the fault geometry  
    if numsources == 1:
        p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source(x_east,y_north,centri_depth,strike,dip,length,width)
    else:
        p,q,r,trired = makemesh_multi_rectangular_sources(x_east,y_north,centri_depth,strike,dip,length,width)
    #after modeling fault geometry, we can calculate the moment magnitude of the iuput source parameters
    #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate green functions
    # pdb.set_trace()    
    momentmag = calc_moment_rect(trired,p,q,r,slip,velo_file_)#calculate the moment magnitude
    # Mw = momentmag[0]
    # pdb.set_trace()
    if momentmag < Mw_prior-1 or momentmag > Mw_prior+1:
        log_posterior_value = -9e15  
        return log_posterior_value #this magnitude is not reasonable, return this value and end function
        
    else: #otherwise, we can calculate data likeihood values of these source parameters 
            
        data = data_use
            
        if data[0] is not None: #yes, we have insar data
            num_dataset = len(data[0]) # how many insar datasets we have
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[0][i])
                    
                InSARdata  =  get_InSAR_LOS_data(data_path)
                InSARcoord = InSARdata[:,0:3]
                InSARvec   = InSARdata[:,3:6]
                InSARlos   = InSARdata[:,6]
                
                numdata    = InSARdata.shape[0]
                
                sigma      = 10**model[sigma_index]

                sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
                    
                #if the data convariance matrix is availuable
                if data_cov[0] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[0][i])
                    insar_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    insar_cov = np.diag(W)
                #calculate data likelihood for source parameters
                
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                # pdb.set_trace()
                #[G1 G2]*[m1 m2]T=G1*m1+G2*m2
                #we can loop all sources and combine them finally
                if numsources == 1:
                    if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                        grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,0.25)
                    if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                        grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,green_store,store_id,velo_file_)  
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape            
                    #for the uniform slip, we only need rake-parallel component
                    #So we reorganize the design matrix of Green's functions according to the rake of each plane
                    #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                    # for a unit slip:
                    # unit_strike_vec = np.cos(np.deg2rad(rake))
                    # unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                    # grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                    # grn_dip    = grn[:,slip.size:]            #get Green's functions for dip-slip
                    # # pdb.set_trace()
                    # #now produce new design matrix of Green's function
                    # G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec
                
                    # grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    # pdb.set_trace()
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,insar_cov)
                else:
                    model_pre = np.zeros((numdata,1)) # model predictions
                    for i in range(0,numsources):
                        if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                            grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],0.25)
                        if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                            grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],green_store,store_id,velo_file_)                          
                        # if NaN exists
                        index = np.where(np.isnan(grn))
                        grn[index] = 0
                        #for the uniform slip, we only need rake-parallel component
                        grn_ = grn[:,0]
                        grn_ = grn_.reshape((grn_.size,1))#keep 2D shape  

                        slip_tmp = slip[i].reshape(1,1)
                        model_pre = model_pre + grn_.dot(slip_tmp)#update model predictions based on source i
                        #pdb.set_trace()
                    objfnllikeli,resdata = likelinew_new(model_pre,datavec,insar_cov) 
                
                
                # pdb.set_trace()
                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value

        if data[1] is not None: #yes, we have gnss data  
            num_dataset = len(data[1])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[1][i])

                GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path) 
                numdata    = GNSSdisp.size      
                    
                sigma      = 10**model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again

                #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    # pdb.set_trace()
                    gnss_cov = np.load(cov_path)
                    # pdb.set_trace()
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    gnss_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                # we use a different method with SAR data but there methods are equal? 2025/03/20
                #calculate data likelihood for source parameters
                if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake_c,nu)
                if green_flag == 2:
                    grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake_c,green_store,store_id,velo_file_)
                # if NaN exists
                index = np.where(np.isnan(grn))
                grn[index] = 0

                #for the uniform slip, we only need rake-parallel component
                #So we reorganize the design matrix of Green's functions according to the rake of each plane
                #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # for a unit slip:
                unit_strike_vec = np.cos(np.deg2rad(rake))
                unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip
                
                #now produce new design matrix of Green's function
                G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec

                objfnllikeli,resdata = likelinew(slip,G,datavec,gnss_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value
        if data[2] is not None: #yes, we have levelling data  
            num_dataset = len(data[2])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[2][i]) 

                Levelcoord,Leveldisp = get_static_level(data_path)
                numdata     = Leveldisp.size
     
                sigma       = model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again 

               #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    level_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    level_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                #calculate data likelihood for source parameters
                if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_level_rect_cutde(Levelcoord,Leveldisp,trired,p,q,r,rake,nu)
                if green_flag == 2:
                    grn,datavec = grn_fun_level_rect_store(Levelcoord,Leveldisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                # if NaN exists
                index = np.where(np.isnan(grn))
                grn[index] = 0
                #for the uniform slip, we only need rake-parallel component
                #So we reorganize the design matrix of Green's functions according to the rake of each plane
                #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # for a unit slip:
                unit_strike_vec = np.cos(np.deg2rad(rake))
                unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip
                
                #now produce new design matrix of Green's function
                G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec
                    
                objfnllikeli,resdata = likelinew(slip,G,datavec,level_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value                   
    # pdb.set_trace()
    pdf = np.float64(log_posterior_value)
    return pdf        


def posterior_multi_rectangular_sources_i(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file,numsources,epi_coords=None,zone_num=None,zone_letter=None):
    '''
    This designs a posterior function for source parameters of multple rectangular source.
    !!!!Specially, coordinates of the fault center are given under WGS84 system

    IN:
        model: source parameters of a rectangular source
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio
        numsources: how many rectangular planes
        velo_file: the velocity structure file
        epi_coords: the WGS84 coordinate of the epicenter (lat, lon), from
                    which the UTM zone is determined. Not needed when
                    zone_num and zone_letter are given
        zone_num: UTM zone number, can be given instead of epi_coords
                  (e.g. determined from the mean data coordinate with
                  get_utm_zone_from_data in utm_zone.py)
        zone_letter: UTM zone letter, see zone_num
    OUT:
        a value of the posterior function for source parameters given observations
    '''
    from foward_model import grn_fun_InSAR_rect_cutde
    from foward_model import grn_fun_InSAR_rect_store
 
    from foward_model import grn_fun_GNSS_rect_cutde
    from foward_model import grn_fun_GNSS_rect_store
 
    from foward_model import grn_fun_level_rect_cutde
    from foward_model import grn_fun_level_rect_store

    from geometry import makemesh_multi_rectangular_sources,makemesh_rectangular_source

    from math import radians
    import math
    import numpy as np
    import utm
    import pdb
    
    # get the UTM zone: either determined from the epicenter coordinates, or
    # given directly (e.g. determined from the mean data coordinate with
    # get_utm_zone_from_data in utm_zone.py)
    if zone_num is None:
        epi_easting, epi_northing, zone_num, zone_letter = utm.from_latlon(*epi_coords)

    # get model parameters that we want to get
    # a uniform rectangular fault plane has 9 parameters
    
    # now we get parameters of the first plane 
    lon_east        = model[0]
    lat_north       = model[1]
    x_east, y_north, _, _ = utm.from_latlon(lat_north, lon_east,force_zone_number=zone_num,force_zone_letter=zone_letter)
    #keep the unit as km since the unit of depth is km
    x_east = x_east/1000
    y_north = y_north/1000

    centri_depth  = model[2]
    strike        = model[3]
    dip           = model[4]
    length        = model[5]
    width         = model[6]
    rake   = model[7] #unit is degree
    # rake          = radians(rake_degree)
    slip          = model[8]
    slip          = slip.reshape(1,1)#1D to 2D array
    # strike_slip   = slip*np.cos(radians(rake))
    # dip_slip      = slip*np.sin(radians(rake))
    
    

    #then we add parameters of another planes
    if numsources > 1:
        for i in range(1,numsources):
            lon_east_  = model[0+i*9]
            lat_north_ =  model[1+i*9]
            x_east_, y_north_, _, _ = utm.from_latlon(lat_north_, lon_east_,force_zone_number=zone_num,force_zone_letter=zone_letter)
            x_east  = np.append(x_east,x_east_/1000)
            y_north = np.append(y_north,y_north_/1000)

            centri_depth  = np.append(centri_depth,model[2+i*9])
            strike        = np.append(strike,model[3+i*9])
            dip           = np.append(dip,model[4+i*9])
            length        = np.append(length,model[5+i*9])
            width         = np.append(width,model[6+i*9])
            rake          = np.append(rake,model[7+i*9])#unit is degree
            slip          = np.append(slip,model[8+i*9].reshape(1,1))
    
    # pdb.set_trace()
    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    #Global parameters
    log_posterior_value = 0
    
    sigma_index     = 9*numsources #sigma parmeters begin from index 9
    
    #first, we need check if the fault geometry is reasonable
    #e.g, the top edge of the fault plane can not be beyond the Earth's surface,
    # pdb.set_trace()
    if numsources > 1:
        # over all planes
        for i in range(numsources):
            dh = 0.5*width[i]*np.sin(radians(dip[i]))
            if dh > centri_depth[i]:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function
            #we add an another condition,2025/03/26
            # if x_east[1] >  x_east[0]:
            #     log_posterior_value = -9e15
            #     return log_posterior_value # this geometry is not reasonable, return this value and end function
    else: 
        # just one plane
            dh = 0.5*width*np.sin(radians(dip))
            if dh > centri_depth:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function          

    # else: #otherwise, we can model the fault geometry  
    if numsources == 1:
        p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source(x_east,y_north,centri_depth,strike,dip,length,width)
    else:
        p,q,r,trired = makemesh_multi_rectangular_sources(x_east,y_north,centri_depth,strike,dip,length,width)
    #after modeling fault geometry, we can calculate the moment magnitude of the iuput source parameters
    #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate green functions
    # pdb.set_trace()    
    momentmag = calc_moment_rect(trired,p,q,r,slip,velo_file_)#calculate the moment magnitude
    # Mw = momentmag[0]
    # pdb.set_trace()
    if momentmag < Mw_prior-1 or momentmag > Mw_prior+1:
        log_posterior_value = -9e15  
        return log_posterior_value #this magnitude is not reasonable, return this value and end function
        
    else: #otherwise, we can calculate data likeihood values of these source parameters 
            
        data = data_use
            
        if data[0] is not None: #yes, we have insar data
            num_dataset = len(data[0]) # how many insar datasets we have
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[0][i])                    
                InSARdata  =  get_InSAR_LOS_data(data_path)
                # InSARcoord = InSARdata[:,0:3]#lon lat
                InSARcoord = convert_to_utm_with_specified_zone(InSARdata[:,0:3], zone_num, zone_letter)
                # pdb.set_trace()
                InSARvec   = InSARdata[:,3:6]
                InSARlos   = InSARdata[:,6]
                
                numdata    = InSARdata.shape[0]
                
                sigma      = 10**model[sigma_index]

                sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
                    
                #if the data convariance matrix is availuable
                if data_cov[0] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[0][i])
                    insar_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    insar_cov = np.diag(W)
                #calculate data likelihood for source parameters
                
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                # pdb.set_trace()
                #[G1 G2]*[m1 m2]T=G1*m1+G2*m2
                #we can loop all sources and combine them finally
                if numsources == 1:
                    if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                        grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,0.25)
                    if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                        grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,green_store,store_id,velo_file_)  
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape            
                    #for the uniform slip, we only need rake-parallel component
                    #So we reorganize the design matrix of Green's functions according to the rake of each plane
                    #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                    # for a unit slip:
                    # unit_strike_vec = np.cos(np.deg2rad(rake))
                    # unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                    # grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                    # grn_dip    = grn[:,slip.size:]            #get Green's functions for dip-slip
                    # # pdb.set_trace()
                    # #now produce new design matrix of Green's function
                    # G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec
                
                    # grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    # pdb.set_trace()
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,insar_cov)
                else:
                    model_pre = np.zeros((numdata,1)) # model predictions
                    for i in range(0,numsources):
                        if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                            grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],0.25)
                        if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                            grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],green_store,store_id,velo_file_)                          
                        # if NaN exists
                        index = np.where(np.isnan(grn))
                        grn[index] = 0
                        #for the uniform slip, we only need rake-parallel component
                        grn_ = grn[:,0]
                        grn_ = grn_.reshape((grn_.size,1))#keep 2D shape  

                        slip_tmp = slip[i].reshape(1,1)
                        model_pre = model_pre + grn_.dot(slip_tmp)#update model predictions based on source i
                        #pdb.set_trace()
                    objfnllikeli,resdata = likelinew_new(model_pre,datavec,insar_cov) 
                
                
                # pdb.set_trace()
                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value

        if data[1] is not None: #yes, we have gnss data  
            num_dataset = len(data[1])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[1][i])

                GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path) 

                GNSScoord = convert_to_utm_with_specified_zone(GNSScoord, zone_num, zone_letter)

                numdata    = GNSSdisp.size      
                    
                sigma      = 10**model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again

                #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    # pdb.set_trace()
                    gnss_cov = np.load(cov_path)
                    # pdb.set_trace()
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    gnss_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                # we use a different method with SAR data but there methods are equal? 2025/03/20
                #calculate data likelihood for source parameters
                if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake_c,nu)
                if green_flag == 2:
                    grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake_c,green_store,store_id,velo_file_)
                # if NaN exists
                index = np.where(np.isnan(grn))
                grn[index] = 0

                #for the uniform slip, we only need rake-parallel component
                #So we reorganize the design matrix of Green's functions according to the rake of each plane
                #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # for a unit slip:
                unit_strike_vec = np.cos(np.deg2rad(rake))
                unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip
                
                #now produce new design matrix of Green's function
                G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec

                objfnllikeli,resdata = likelinew(slip,G,datavec,gnss_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value
        if data[2] is not None: #yes, we have levelling data  
            num_dataset = len(data[2])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[2][i]) 

                Levelcoord,Leveldisp = get_static_level(data_path)
                Levelcoord = convert_to_utm_with_specified_zone(Levelcoord, zone_num, zone_letter)
                numdata     = Leveldisp.size
     
                sigma       = model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again 

               #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    level_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    level_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                #calculate data likelihood for source parameters
                if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_level_rect_cutde(Levelcoord,Leveldisp,trired,p,q,r,rake,nu)
                if green_flag == 2:
                    grn,datavec = grn_fun_level_rect_store(Levelcoord,Leveldisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                # if NaN exists
                index = np.where(np.isnan(grn))
                grn[index] = 0
                #for the uniform slip, we only need rake-parallel component
                #So we reorganize the design matrix of Green's functions according to the rake of each plane
                #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # for a unit slip:
                unit_strike_vec = np.cos(np.deg2rad(rake))
                unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip
                
                #now produce new design matrix of Green's function
                G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec
                    
                objfnllikeli,resdata = likelinew(slip,G,datavec,level_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value                   
    # pdb.set_trace()
    pdf = np.float64(log_posterior_value)
    return pdf        




def posterior_multi_segment_rectangular_sources(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file,numsources,segment_coord):
    '''
    26/03/2025
    This designs a posterior function for multiple rectangular sources when the top edge of each rectangular is fxed
    IN:
        model: source parameters of a rectangular source [dip width-along-dip slip rake]
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio   
        velo_file: the velocity structure file   
        numsources: how many rectangular planes
        segment_coord: coordinates of segments

    OUT:
        a value of the posterior function for source parameters given observations
    
    '''
    from foward_model import grn_fun_InSAR_rect_store
    from foward_model import grn_fun_InSAR_rect_cutde

    from foward_model import grn_fun_GNSS_rect_cutde
    from foward_model import grn_fun_GNSS_rect_store
 
    from foward_model import grn_fun_level_rect_cutde
    from foward_model import grn_fun_level_rect_store
    
    import math
    import numpy as np
    import pdb
    from geometry import makemesh_rectangular_source_multi_segment_new
    
    # get model parameters that we want to get
    # a uniform rectangular fault plane with fixed top edge has 4 parameters 
    
    # now we get parameters of the first plane 
    dip         = model[0]
    width       = model[1]
    rake        = model[2] #unit is degree
    # rake          = radians(rake_degree)
    slip        = model[3]
    slip        = slip.reshape(1,1)#1D to 2D array
    # strike_slip   = slip*np.cos(radians(rake))
    # dip_slip      = slip*np.sin(radians(rake))
    # pdb.set_trace()
    #then we add parameters of another planes
    if numsources > 1:
        for i in range(1,numsources):
            dip   = np.append(dip,model[0+i*4])
            width = np.append(width,model[1+i*4])
            rake  = np.append(rake,model[2+i*4])#unit is degree
            slip  = np.append(slip,model[3+i*4].reshape(1,1))
    
    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    #Global parameters
    log_posterior_value = 0
    sigma_index     = 4*numsources #sigma parmeters begin from index 9


    #get segment divisions
    surf_trace = read_seg_coord(segment_coord)
    
    # else: #otherwise, we can model the fault geometry  
    if numsources == 1:
        p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source_multi_segment_new(surf_trace,[dip],[width])
    else:
        p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source_multi_segment_new(surf_trace,dip,width)
    #after modeling fault geometry, we can calculate the moment magnitude of the iuput source parameters
    #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate green functions
        
    momentmag = calc_moment_rect(trired,p,q,r,slip,velo_file_)#calculate the moment magnitude
    # print(Mw_prior)
    print(momentmag)
    # Mw = momentmag[0]
    # pdb.set_trace()
    if momentmag < Mw_prior-3 or momentmag > Mw_prior+3:
        log_posterior_value = -9e15  
        return log_posterior_value #this magnitude is not reasonable, return this value and end function    

    else: #otherwise, we can calculate data likeihood values of these source parameters  
        data = data_use 
        if data[0] is not None: #yes, we have insar data
            num_dataset = len(data[0]) # how many insar datasets we have
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[0][i])
                    
                InSARdata  =  get_InSAR_LOS_data(data_path)
                InSARcoord = InSARdata[:,0:3]
                InSARvec   = InSARdata[:,3:6]
                InSARlos   = InSARdata[:,6]
                
                numdata    = InSARdata.shape[0]
                
                sigma      = 10**model[sigma_index]

                sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
                    
                #if the data convariance matrix is availuable
                if data_cov[0] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[0][i])
                    insar_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    insar_cov = np.diag(W)
                #calculate data likelihood for source parameters
                
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                # pdb.set_trace()
                #[G1 G2]*[m1 m2]T=G1*m1+G2*m2
                #we can loop all sources and combine them finally
                if numsources == 1:
                    if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                        grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,0.25)
                    if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                        grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,green_store,store_id,velo_file_)  
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape            
                    #for the uniform slip, we only need rake-parallel component
                    #So we reorganize the design matrix of Green's functions according to the rake of each plane
                    #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                    # for a unit slip:
                    # unit_strike_vec = np.cos(np.deg2rad(rake))
                    # unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                    # grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                    # grn_dip    = grn[:,slip.size:]            #get Green's functions for dip-slip
                    # # pdb.set_trace()
                    # #now produce new design matrix of Green's function
                    # G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec
                
                    # grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    # pdb.set_trace()
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,insar_cov)
                else:
                    model_pre = np.zeros((numdata,1)) # model predictions
                    for i in range(0,numsources):
                        if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                            grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],0.25)
                        if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                            grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],green_store,store_id,velo_file_)                          
                        # if NaN exists
                        index = np.where(np.isnan(grn))
                        grn[index] = 0
                        #for the uniform slip, we only need rake-parallel component
                        grn_ = grn[:,0]
                        grn_ = grn_.reshape((grn_.size,1))#keep 2D shape  

                        slip_tmp = slip[i].reshape(1,1)
                        model_pre = model_pre + grn_.dot(slip_tmp)#update model predictions based on source i
                        #pdb.set_trace()
                    objfnllikeli,resdata = likelinew_new(model_pre,datavec,insar_cov) 
                # pdb.set_trace()
                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value

        if data[1] is not None: #yes, we have gnss data  
            num_dataset = len(data[1])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[1][i])
                GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path) 
                numdata    = GNSSdisp.size      
                sigma      = 10**model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again
                #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    # pdb.set_trace()
                    gnss_cov = np.load(cov_path)
                    # pdb.set_trace()
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    gnss_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                # we use a different method with SAR data but there methods are equal? 2025/03/20
                #calculate data likelihood for source parameters
                #print('have pass')


                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                # pdb.set_trace()
                #[G1 G2]*[m1 m2]T=G1*m1+G2*m2
                #we can loop all sources and combine them finally
                if numsources == 1:
                    if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                        grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake,nu)
                    if green_flag == 2:
                        grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape  
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,gnss_cov)
                else:
                    model_pre = np.zeros((numdata,1)) # model predictions
                    for i in range(0,numsources):
                        if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                            grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired[i,:].reshape(1, -1),p,q,r,rake[i],nu)
                        if green_flag == 2:
                            grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired[i,:].reshape(1, -1),p,q,r,rake[i],green_store,store_id,velo_file_)
                        # if NaN exists
                        index = np.where(np.isnan(grn))
                        grn[index] = 0
                        #for the uniform slip, we only need rake-parallel component
                        grn_ = grn[:,0]
                        grn_ = grn_.reshape((grn_.size,1))#keep 2D shape  

                        slip_tmp = slip[i].reshape(1,1)
                        model_pre = model_pre + grn_.dot(slip_tmp)#update model predictions based on source i
                        # pdb.set_trace()
                    objfnllikeli,resdata = likelinew_new(model_pre,datavec,gnss_cov) 
                # if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                #     grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake_c,nu)
                # if green_flag == 2:
                #     grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake_c,green_store,store_id,velo_file_)
                # # if NaN exists
                # index = np.where(np.isnan(grn))
                # grn[index] = 0

                # #for the uniform slip, we only need rake-parallel component
                # #So we reorganize the design matrix of Green's functions according to the rake of each plane
                # #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # # for a unit slip:
                # unit_strike_vec = np.cos(np.deg2rad(rake))
                # unit_dip_vec    = np.sin(np.deg2rad(rake))
                # # pdb.set_trace()
                # grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                # grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip
                
                # #now produce new design matrix of Green's function
                # G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec

                # objfnllikeli,resdata = likelinew(slip,G,datavec,gnss_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value
        if data[2] is not None: #yes, we have levelling data  
            num_dataset = len(data[2])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[2][i]) 

                Levelcoord,Leveldisp = get_static_level(data_path)
                numdata     = Leveldisp.size
     
                sigma       = model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again 

               #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    level_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    level_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                #calculate data likelihood for source parameters
                if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_level_rect_cutde(Levelcoord,Leveldisp,trired,p,q,r,rake,nu)
                if green_flag == 2:
                    grn,datavec = grn_fun_level_rect_store(Levelcoord,Leveldisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                # if NaN exists
                index = np.where(np.isnan(grn))
                grn[index] = 0
                #for the uniform slip, we only need rake-parallel component
                #So we reorganize the design matrix of Green's functions according to the rake of each plane
                #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # for a unit slip:
                unit_strike_vec = np.cos(np.deg2rad(rake))
                unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip
                
                #now produce new design matrix of Green's function
                G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec
                    
                objfnllikeli,resdata = likelinew(slip,G,datavec,level_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value                   
    # pdb.set_trace()
    pdf = np.float64(log_posterior_value)
    return pdf        



def posterior_multi_segment_rectangular_sources_i(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file,numsources,segment_coord,epi_coord):
    '''
    04/07/2026
    This designs a posterior function for multiple rectangular sources when the top edge of each rectangular is fixed.
    The input data_use coordinates are in lon/lat (WGS84) and segment_coord coordinates are in lon/lat (WGS84).
    This is the lon/lat version of posterior_multi_segment_rectangular_sources.

    IN:
        model: source parameters of a rectangular source [dip width-along-dip slip rake]
        home: Home directory
        data_use: filenames of datasets (coordinates in lon, lat, WGS84)
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio
        velo_file: the velocity structure file
        numsources: how many rectangular planes
        segment_coord: file paths of segments, each file contains two columns: lon, lat (WGS84)
        epi_coord: the WGS84 coordinate of the epicenter (lat, lon), used to determine UTM zone

    OUT:
        a value of the posterior function for source parameters given observations

    '''
    from foward_model import grn_fun_InSAR_rect_store
    from foward_model import grn_fun_InSAR_rect_cutde

    from foward_model import grn_fun_GNSS_rect_cutde
    from foward_model import grn_fun_GNSS_rect_store

    from foward_model import grn_fun_level_rect_cutde
    from foward_model import grn_fun_level_rect_store

    import math
    import numpy as np
    import utm
    import pdb
    from geometry import makemesh_rectangular_source_multi_segment_new

    # get UTM zones based on the epicenter coordinates
    epi_easting, epi_northing, zone_num, zone_letter = utm.from_latlon(*epi_coord)

    # get model parameters that we want to get
    # a uniform rectangular fault plane with fixed top edge has 4 parameters

    # now we get parameters of the first plane
    dip         = model[0]
    width       = model[1]
    rake        = model[2] #unit is degree
    # rake          = radians(rake_degree)
    slip        = model[3]
    slip        = slip.reshape(1,1)#1D to 2D array
    # strike_slip   = slip*np.cos(radians(rake))
    # dip_slip      = slip*np.sin(radians(rake))
    # pdb.set_trace()
    #then we add parameters of another planes
    if numsources > 1:
        for i in range(1,numsources):
            dip   = np.append(dip,model[0+i*4])
            width = np.append(width,model[1+i*4])
            rake  = np.append(rake,model[2+i*4])#unit is degree
            slip  = np.append(slip,model[3+i*4].reshape(1,1))

    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    #Global parameters
    log_posterior_value = 0
    sigma_index     = 4*numsources #sigma parmeters begin from index 9


    #get segment divisions, converting from lon/lat to UTM (km)
    surf_trace = read_seg_coord_latlon(segment_coord, zone_num, zone_letter)

    # else: #otherwise, we can model the fault geometry
    if numsources == 1:
        p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source_multi_segment_new(surf_trace,[dip],[width])
    else:
        p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source_multi_segment_new(surf_trace,dip,width)
    #after modeling fault geometry, we can calculate the moment magnitude of the iuput source parameters
    #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate green functions

    momentmag = calc_moment_rect(trired,p,q,r,slip,velo_file_)#calculate the moment magnitude
    # print(Mw_prior)
    # print(momentmag)
    # Mw = momentmag[0]
    # pdb.set_trace()
    if momentmag < Mw_prior-3 or momentmag > Mw_prior+3:
        log_posterior_value = -9e15
        return log_posterior_value #this magnitude is not reasonable, return this value and end function

    else: #otherwise, we can calculate data likeihood values of these source parameters
        data = data_use
        if data[0] is not None: #yes, we have insar data
            num_dataset = len(data[0]) # how many insar datasets we have
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[0][i])

                InSARdata  =  get_InSAR_LOS_data(data_path)
                # Convert InSAR coordinates from lon/lat to UTM (km)
                InSARcoord = convert_to_utm_with_specified_zone(InSARdata[:,0:3], zone_num, zone_letter)
                InSARvec   = InSARdata[:,3:6]
                InSARlos   = InSARdata[:,6]

                numdata    = InSARdata.shape[0]

                sigma      = 10**model[sigma_index]

                sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again

                #if the data convariance matrix is availuable
                if data_cov[0] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[0][i])
                    insar_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    insar_cov = np.diag(W)
                #calculate data likelihood for source parameters

                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                # pdb.set_trace()
                #[G1 G2]*[m1 m2]T=G1*m1+G2*m2
                #we can loop all sources and combine them finally
                if numsources == 1:
                    if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                        grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,0.25)
                    if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                        grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,green_store,store_id,velo_file_)
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    #for the uniform slip, we only need rake-parallel component
                    #So we reorganize the design matrix of Green's functions according to the rake of each plane
                    #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                    # for a unit slip:
                    # unit_strike_vec = np.cos(np.deg2rad(rake))
                    # unit_dip_vec    = np.sin(np.deg2rad(rake))

                    # grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                    # grn_dip    = grn[:,slip.size:]            #get Green's functions for dip-slip
                    # # pdb.set_trace()
                    # #now produce new design matrix of Green's function
                    # G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec

                    # grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    # pdb.set_trace()
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,insar_cov)
                else:
                    model_pre = np.zeros((numdata,1)) # model predictions
                    for i in range(0,numsources):
                        if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                            grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],0.25)
                        if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                            grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],green_store,store_id,velo_file_)
                        # if NaN exists
                        index = np.where(np.isnan(grn))
                        grn[index] = 0
                        #for the uniform slip, we only need rake-parallel component
                        grn_ = grn[:,0]
                        grn_ = grn_.reshape((grn_.size,1))#keep 2D shape

                        slip_tmp = slip[i].reshape(1,1)
                        model_pre = model_pre + grn_.dot(slip_tmp)#update model predictions based on source i
                        #pdb.set_trace()
                    objfnllikeli,resdata = likelinew_new(model_pre,datavec,insar_cov)
                # pdb.set_trace()
                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value

        if data[1] is not None: #yes, we have gnss data
            num_dataset = len(data[1])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[1][i])
                GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path)
                # Convert GNSS coordinates from lon/lat to UTM (km)
                GNSScoord = convert_to_utm_with_specified_zone(GNSScoord, zone_num, zone_letter)
                numdata    = GNSSdisp.size
                sigma      = 10**model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again
                #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    # pdb.set_trace()
                    gnss_cov = np.load(cov_path)
                    # pdb.set_trace()
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    gnss_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                # we use a different method with SAR data but there methods are equal? 2025/03/20
                #calculate data likelihood for source parameters
                #print('have pass')


                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                # pdb.set_trace()
                #[G1 G2]*[m1 m2]T=G1*m1+G2*m2
                #we can loop all sources and combine them finally
                if numsources == 1:
                    if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                        grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake,nu)
                    if green_flag == 2:
                        grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,gnss_cov)
                else:
                    model_pre = np.zeros((numdata,1)) # model predictions
                    for i in range(0,numsources):
                        if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                            grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired[i,:].reshape(1, -1),p,q,r,rake[i],nu)
                        if green_flag == 2:
                            grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired[i,:].reshape(1, -1),p,q,r,rake[i],green_store,store_id,velo_file_)
                        # if NaN exists
                        index = np.where(np.isnan(grn))
                        grn[index] = 0
                        #for the uniform slip, we only need rake-parallel component
                        grn_ = grn[:,0]
                        grn_ = grn_.reshape((grn_.size,1))#keep 2D shape

                        slip_tmp = slip[i].reshape(1,1)
                        model_pre = model_pre + grn_.dot(slip_tmp)#update model predictions based on source i
                        # pdb.set_trace()
                    objfnllikeli,resdata = likelinew_new(model_pre,datavec,gnss_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value
        if data[2] is not None: #yes, we have levelling data
            num_dataset = len(data[2])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[2][i])

                Levelcoord,Leveldisp = get_static_level(data_path)
                # Convert Level coordinates from lon/lat to UTM (km)
                Levelcoord = convert_to_utm_with_specified_zone(Levelcoord, zone_num, zone_letter)
                numdata     = Leveldisp.size

                sigma       = model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again

               #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    level_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    level_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                #calculate data likelihood for source parameters
                if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_level_rect_cutde(Levelcoord,Leveldisp,trired,p,q,r,rake,nu)
                if green_flag == 2:
                    grn,datavec = grn_fun_level_rect_store(Levelcoord,Leveldisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                # if NaN exists
                index = np.where(np.isnan(grn))
                grn[index] = 0
                #for the uniform slip, we only need rake-parallel component
                #So we reorganize the design matrix of Green's functions according to the rake of each plane
                #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # for a unit slip:
                unit_strike_vec = np.cos(np.deg2rad(rake))
                unit_dip_vec    = np.sin(np.deg2rad(rake))

                grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip

                #now produce new design matrix of Green's function
                G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec

                objfnllikeli,resdata = likelinew(slip,G,datavec,level_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value
    # pdb.set_trace()
    pdf = np.float64(log_posterior_value)
    return pdf

def posterior_multi_mixed_rectangular_sources(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file,numsources1,numsources2,segment_coord):
    '''
    This designs a posterior function for mixed multiple rectangular sources that some are planes with fixed top edges and others are free planes

    29/03/2025
    This designs a posterior function for multiple rectangular sources when the top edge of each rectangular is fxed
    IN:
        model: source parameters of a rectangular source [dip width-along-dip slip rake]
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio   
        velo_file: the velocity structure file   
        numsources1: how many rectangular planes, which top edge are fixed
        numsources2: how many rectangular planes, which are free
        segment_coord: coordinates of segments

    OUT:
        a value of the posterior function for source parameters given observations

    '''
    from foward_model import grn_fun_InSAR_rect_cutde
    from foward_model import grn_fun_InSAR_rect_store
 
    from foward_model import grn_fun_GNSS_rect_cutde
    from foward_model import grn_fun_GNSS_rect_store
 
    from foward_model import grn_fun_level_rect_cutde
    from foward_model import grn_fun_level_rect_store

    from geometry import makemesh_multi_rectangular_sources,makemesh_rectangular_source,makemesh_rectangular_source_multi_segment_new

    from math import radians
    import math
    import numpy as np
    import pdb
    # get model parameters that we want to get
    ###########
    # a uniform rectangular fault plane with fixed top edge has 4 parameters 
    # now we get parameters of all planes with fixed top edge
    model_type1 = model[0:numsources1*4]
    # now we get parameters of the first plane 
    dip_1         = model_type1[0]
    width_1       = model_type1[1]
    rake_1        = model_type1[2] #unit is degree
    # rake          = radians(rake_degree)
    slip_1        = model_type1[3]
    slip_1        = slip_1.reshape(1,1)#1D to 2D array
    # strike_slip   = slip*np.cos(radians(rake))
    # dip_slip      = slip*np.sin(radians(rake))
    # pdb.set_trace()
    #then we add parameters of another planes
    if numsources1 > 1:
        for i in range(1,numsources1):
            dip_1   = np.append(dip_1,model[0+i*4])
            width_1 = np.append(width_1,model[1+i*4])
            rake_1  = np.append(rake_1,model[2+i*4])#unit is degree
            slip_1  = np.append(slip_1,model[3+i*4].reshape(1,1))
    
    ###########
    #a free uniform rectangular fault plane has 9 parameters
    model_type2 = model[numsources1*4:numsources1*4+numsources2*9]
    # now we get parameters of the first plane 
    x_east_2        = model_type2[0]
    y_north_2       = model_type2[1]
    centri_depth_2  = model_type2[2]
    strike_2        = model_type2[3]
    dip_2           = model_type2[4]
    length_2        = model_type2[5]
    width_2         = model_type2[6]
    rake_2          = model_type2[7] #unit is degree
    # rake          = radians(rake_degree)
    slip_2          = model_type2[8]
    slip_2          = slip_2.reshape(1,1)#1D to 2D array
    # strike_slip   = slip*np.cos(radians(rake))
    # dip_slip      = slip*np.sin(radians(rake))
    
    #then we add parameters of another planes
    if numsources2 > 1:
        for i in range(1,numsources2):
            x_east_2  = np.append(x_east_2,model[0+i*9])
            y_north_2 = np.append(y_north_2,model[1+i*9])
            centri_depth_2  = np.append(centri_depth_2,model[2+i*9])
            strike_2        = np.append(strike_2,model[3+i*9])
            dip_2           = np.append(dip_2,model[4+i*9])
            length_2        = np.append(length_2,model[5+i*9])
            width_2         = np.append(width_2,model[6+i*9])
            rake_2          = np.append(rake_2,model[7+i*9])#unit is degree
            slip_2          = np.append(slip_2,model[8+i*9].reshape(1,1))  

    ########### 
    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    #Global parameters
    log_posterior_value = 0
    sigma_index     = 4*numsources1+9*numsources2 #sigma parmeters begin from index 9+4


    ########### compute geometry for two differet sources
    #get segment divisions
    surf_trace = read_seg_coord(segment_coord)
    # else: #otherwise, we can model the fault geometry  
    if numsources1 == 1:
        p_1,q_1,r_1,trired_1,xfau_1,yfau_1,zfau_1 = makemesh_rectangular_source_multi_segment_new(surf_trace,[dip_1],[width_1])
    else:
        p_1,q_1,r_1,trired_1,xfau_1,yfau_1,zfau_1 = makemesh_rectangular_source_multi_segment_new(surf_trace,dip_1,width_1)

    #for free planes, we need check if the fault geometry is reasonable
    #e.g, the top edge of the fault plane can not be beyond the Earth's surface,
    # pdb.set_trace()
    if numsources2 > 1:
        # over all planes
        for i in range(numsources2):
            dh = 0.5*width_2[i]*np.sin(radians(dip_2[i]))
            if dh > centri_depth_2[i]:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function
            #we add an another condition,2025/03/26
            if x_east_2[1] >  x_east_2[0]:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function
    else: 
        # just one plane
            dh = 0.5*width_2*np.sin(radians(dip_2))
            if dh > centri_depth_2:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function          

    # else: #otherwise, we can model the fault geometry  
    if numsources2 == 1:
        p_2,q_2,r_2,trired_2,xfau_2,yfau_2,zfau_2 = makemesh_rectangular_source(x_east_2,y_north_2,centri_depth_2,strike_2,dip_2,length_2,width_2)
    else:
        p_2,q_2,r_2,trired_2 = makemesh_multi_rectangular_sources(x_east_2,y_north_2,centri_depth_2,strike_2,dip_2,length_2,width_2)
    
    #now we combine two geometry results
    p = np.vstack((p_1,p_2))
    q = np.vstack((q_1,q_2))
    r = np.vstack((r_1,r_2))
    trired = np.vstack((trired_1,trired_2+p_1.shape[0]))
    slip_1 = slip_1.reshape(-1,1)
    slip_2 = slip_2.reshape(-1,1)
    slip   = np.vstack((slip_1,slip_2))
    rake  = np.hstack((rake_1,rake_2))
    numsources = numsources1 + numsources2

    #after modeling fault geometry, we can calculate the moment magnitude of the iuput source parameters
    #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate green functions
    momentmag = calc_moment_rect(trired,p,q,r,slip,velo_file_)#calculate the moment magnitude
    # Mw = momentmag[0]
    # pdb.set_trace()
    if momentmag < Mw_prior-1 or momentmag > Mw_prior+1:
        log_posterior_value = -9e15  
        return log_posterior_value #this magnitude is not reasonable, return this value and end function    

    else: #otherwise, we can calculate data likeihood values of these source parameters 
            
        data = data_use
            
        if data[0] is not None: #yes, we have insar data
            num_dataset = len(data[0]) # how many insar datasets we have
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[0][i])
                    
                InSARdata  =  get_InSAR_LOS_data(data_path)
                InSARcoord = InSARdata[:,0:3]
                InSARvec   = InSARdata[:,3:6]
                InSARlos   = InSARdata[:,6]
                
                numdata    = InSARdata.shape[0]
                
                sigma      = 10**model[sigma_index]

                sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
                    
                #if the data convariance matrix is availuable
                if data_cov[0] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[0][i])
                    insar_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    insar_cov = np.diag(W)
                #calculate data likelihood for source parameters
                
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                # pdb.set_trace()
                #[G1 G2]*[m1 m2]T=G1*m1+G2*m2
                #we can loop all sources and combine them finally
                if numsources == 1:
                    if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                        grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,0.25)
                    if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                        grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,green_store,store_id,velo_file_)  
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape            
                    #for the uniform slip, we only need rake-parallel component
                    #So we reorganize the design matrix of Green's functions according to the rake of each plane
                    #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                    # for a unit slip:
                    # unit_strike_vec = np.cos(np.deg2rad(rake))
                    # unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                    # grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                    # grn_dip    = grn[:,slip.size:]            #get Green's functions for dip-slip
                    # # pdb.set_trace()
                    # #now produce new design matrix of Green's function
                    # G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec
                
                    # grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    # pdb.set_trace()
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,insar_cov)
                else:
                    model_pre = np.zeros((numdata,1)) # model predictions
                    for i in range(0,numsources):
                        if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                            grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],0.25)
                        if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                            grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],green_store,store_id,velo_file_)                          
                        # if NaN exists
                        index = np.where(np.isnan(grn))
                        grn[index] = 0
                        #for the uniform slip, we only need rake-parallel component
                        grn_ = grn[:,0]
                        grn_ = grn_.reshape((grn_.size,1))#keep 2D shape  

                        slip_tmp = slip[i].reshape(1,1)
                        model_pre = model_pre + grn_.dot(slip_tmp)#update model predictions based on source i
                        #pdb.set_trace()
                    objfnllikeli,resdata = likelinew_new(model_pre,datavec,insar_cov) 
                
                
                # pdb.set_trace()
                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value

        if data[1] is not None: #yes, we have gnss data  
            num_dataset = len(data[1])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[1][i])

                GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path) 
                numdata    = GNSSdisp.size      
                    
                sigma      = 10**model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again

                #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    # pdb.set_trace()
                    gnss_cov = np.load(cov_path)
                    # pdb.set_trace()
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    gnss_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                # we use a different method with SAR data but there methods are equal? 2025/03/20
                #calculate data likelihood for source parameters
                if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake_c,nu)
                if green_flag == 2:
                    grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake_c,green_store,store_id,velo_file_)
                # if NaN exists
                index = np.where(np.isnan(grn))
                grn[index] = 0

                #for the uniform slip, we only need rake-parallel component
                #So we reorganize the design matrix of Green's functions according to the rake of each plane
                #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # for a unit slip:
                unit_strike_vec = np.cos(np.deg2rad(rake))
                unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip
                
                #now produce new design matrix of Green's function
                G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec

                objfnllikeli,resdata = likelinew(slip,G,datavec,gnss_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value
        if data[2] is not None: #yes, we have levelling data  
            num_dataset = len(data[2])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[2][i]) 

                Levelcoord,Leveldisp = get_static_level(data_path)
                numdata     = Leveldisp.size
     
                sigma       = model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again 

               #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    level_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    level_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                #calculate data likelihood for source parameters
                if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_level_rect_cutde(Levelcoord,Leveldisp,trired,p,q,r,rake,nu)
                if green_flag == 2:
                    grn,datavec = grn_fun_level_rect_store(Levelcoord,Leveldisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                # if NaN exists
                index = np.where(np.isnan(grn))
                grn[index] = 0
                #for the uniform slip, we only need rake-parallel component
                #So we reorganize the design matrix of Green's functions according to the rake of each plane
                #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # for a unit slip:
                unit_strike_vec = np.cos(np.deg2rad(rake))
                unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip
                
                #now produce new design matrix of Green's function
                G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec
                    
                objfnllikeli,resdata = likelinew(slip,G,datavec,level_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value                   
    # pdb.set_trace()
    pdf = np.float64(log_posterior_value)
    return pdf        


def posterior_multi_mixed_rectangular_sources(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file,numsources1,numsources2,segment_coord):
    '''
    This designs a posterior function for mixed multiple rectangular sources that some are planes with fixed top edges and others are free planes

    29/03/2025
    This designs a posterior function for multiple rectangular sources when the top edge of each rectangular is fxed
    IN:
        model: source parameters of a rectangular source [dip width-along-dip slip rake]
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio   
        velo_file: the velocity structure file   
        numsources1: how many rectangular planes, which top edge are fixed
        numsources2: how many rectangular planes, which are free
        segment_coord: coordinates of segments

    OUT:
        a value of the posterior function for source parameters given observations

    '''
    from foward_model import grn_fun_InSAR_rect_cutde
    from foward_model import grn_fun_InSAR_rect_store
 
    from foward_model import grn_fun_GNSS_rect_cutde
    from foward_model import grn_fun_GNSS_rect_store
 
    from foward_model import grn_fun_level_rect_cutde
    from foward_model import grn_fun_level_rect_store

    from geometry import makemesh_multi_rectangular_sources,makemesh_rectangular_source,makemesh_rectangular_source_multi_segment_new

    from math import radians
    import math
    import numpy as np
    import pdb
    # get model parameters that we want to get
    ###########
    # a uniform rectangular fault plane with fixed top edge has 4 parameters 
    # now we get parameters of all planes with fixed top edge
    model_type1 = model[0:numsources1*4]
    # now we get parameters of the first plane 
    dip_1         = model_type1[0]
    width_1       = model_type1[1]
    rake_1        = model_type1[2] #unit is degree
    # rake          = radians(rake_degree)
    slip_1        = model_type1[3]
    slip_1        = slip_1.reshape(1,1)#1D to 2D array
    # strike_slip   = slip*np.cos(radians(rake))
    # dip_slip      = slip*np.sin(radians(rake))
    # pdb.set_trace()
    #then we add parameters of another planes
    if numsources1 > 1:
        for i in range(1,numsources1):
            dip_1   = np.append(dip_1,model[0+i*4])
            width_1 = np.append(width_1,model[1+i*4])
            rake_1  = np.append(rake_1,model[2+i*4])#unit is degree
            slip_1  = np.append(slip_1,model[3+i*4].reshape(1,1))
    
    ###########
    #a free uniform rectangular fault plane has 9 parameters
    model_type2 = model[numsources1*4:numsources1*4+numsources2*9]
    # now we get parameters of the first plane 
    x_east_2        = model_type2[0]
    y_north_2       = model_type2[1]
    centri_depth_2  = model_type2[2]
    strike_2        = model_type2[3]
    dip_2           = model_type2[4]
    length_2        = model_type2[5]
    width_2         = model_type2[6]
    rake_2          = model_type2[7] #unit is degree
    # rake          = radians(rake_degree)
    slip_2          = model_type2[8]
    slip_2          = slip_2.reshape(1,1)#1D to 2D array
    # strike_slip   = slip*np.cos(radians(rake))
    # dip_slip      = slip*np.sin(radians(rake))
    
    #then we add parameters of another planes
    if numsources2 > 1:
        for i in range(1,numsources2):
            x_east_2  = np.append(x_east_2,model[0+i*9])
            y_north_2 = np.append(y_north_2,model[1+i*9])
            centri_depth_2  = np.append(centri_depth_2,model[2+i*9])
            strike_2        = np.append(strike_2,model[3+i*9])
            dip_2           = np.append(dip_2,model[4+i*9])
            length_2        = np.append(length_2,model[5+i*9])
            width_2         = np.append(width_2,model[6+i*9])
            rake_2          = np.append(rake_2,model[7+i*9])#unit is degree
            slip_2          = np.append(slip_2,model[8+i*9].reshape(1,1))  

    ########### 
    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    #Global parameters
    log_posterior_value = 0
    sigma_index     = 4*numsources1+9*numsources2 #sigma parmeters begin from index 9+4


    ########### compute geometry for two differet sources
    #get segment divisions
    surf_trace = read_seg_coord(segment_coord)
    # else: #otherwise, we can model the fault geometry  
    if numsources1 == 1:
        p_1,q_1,r_1,trired_1,xfau_1,yfau_1,zfau_1 = makemesh_rectangular_source_multi_segment_new(surf_trace,[dip_1],[width_1])
    else:
        p_1,q_1,r_1,trired_1,xfau_1,yfau_1,zfau_1 = makemesh_rectangular_source_multi_segment_new(surf_trace,dip_1,width_1)

    #for free planes, we need check if the fault geometry is reasonable
    #e.g, the top edge of the fault plane can not be beyond the Earth's surface,
    # pdb.set_trace()
    if numsources2 > 1:
        # over all planes
        for i in range(numsources2):
            dh = 0.5*width_2[i]*np.sin(radians(dip_2[i]))
            if dh > centri_depth_2[i]:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function
            #we add an another condition,2025/03/26
            if x_east_2[1] >  x_east_2[0]:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function
    else: 
        # just one plane
            dh = 0.5*width_2*np.sin(radians(dip_2))
            if dh > centri_depth_2:
                log_posterior_value = -9e15
                return log_posterior_value # this geometry is not reasonable, return this value and end function          

    # else: #otherwise, we can model the fault geometry  
    if numsources2 == 1:
        p_2,q_2,r_2,trired_2,xfau_2,yfau_2,zfau_2 = makemesh_rectangular_source(x_east_2,y_north_2,centri_depth_2,strike_2,dip_2,length_2,width_2)
    else:
        p_2,q_2,r_2,trired_2 = makemesh_multi_rectangular_sources(x_east_2,y_north_2,centri_depth_2,strike_2,dip_2,length_2,width_2)
    
    #now we combine two geometry results
    p = np.vstack((p_1,p_2))
    q = np.vstack((q_1,q_2))
    r = np.vstack((r_1,r_2))
    trired = np.vstack((trired_1,trired_2+p_1.shape[0]))
    slip_1 = slip_1.reshape(-1,1)
    slip_2 = slip_2.reshape(-1,1)
    slip   = np.vstack((slip_1,slip_2))
    rake  = np.hstack((rake_1,rake_2))
    numsources = numsources1 + numsources2

    #after modeling fault geometry, we can calculate the moment magnitude of the iuput source parameters
    #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate green functions
    momentmag = calc_moment_rect(trired,p,q,r,slip,velo_file_)#calculate the moment magnitude
    # Mw = momentmag[0]
    # pdb.set_trace()
    if momentmag < Mw_prior-1 or momentmag > Mw_prior+1:
        log_posterior_value = -9e15  
        return log_posterior_value #this magnitude is not reasonable, return this value and end function    

    else: #otherwise, we can calculate data likeihood values of these source parameters 
            
        data = data_use
            
        if data[0] is not None: #yes, we have insar data
            num_dataset = len(data[0]) # how many insar datasets we have
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[0][i])
                    
                InSARdata  =  get_InSAR_LOS_data(data_path)
                InSARcoord = InSARdata[:,0:3]
                InSARvec   = InSARdata[:,3:6]
                InSARlos   = InSARdata[:,6]
                
                numdata    = InSARdata.shape[0]
                
                sigma      = 10**model[sigma_index]

                sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
                    
                #if the data convariance matrix is availuable
                if data_cov[0] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[0][i])
                    insar_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    insar_cov = np.diag(W)
                #calculate data likelihood for source parameters
                
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                # pdb.set_trace()
                #[G1 G2]*[m1 m2]T=G1*m1+G2*m2
                #we can loop all sources and combine them finally
                if numsources == 1:
                    if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                        grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,0.25)
                    if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                        grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,green_store,store_id,velo_file_)  
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape            
                    #for the uniform slip, we only need rake-parallel component
                    #So we reorganize the design matrix of Green's functions according to the rake of each plane
                    #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                    # for a unit slip:
                    # unit_strike_vec = np.cos(np.deg2rad(rake))
                    # unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                    # grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                    # grn_dip    = grn[:,slip.size:]            #get Green's functions for dip-slip
                    # # pdb.set_trace()
                    # #now produce new design matrix of Green's function
                    # G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec
                
                    # grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    # pdb.set_trace()
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,insar_cov)
                else:
                    model_pre = np.zeros((numdata,1)) # model predictions
                    for i in range(0,numsources):
                        if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                            grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],0.25)
                        if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                            grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired[i,:].reshape(1, -1),p,q,r,rake[i],green_store,store_id,velo_file_)                          
                        # if NaN exists
                        index = np.where(np.isnan(grn))
                        grn[index] = 0
                        #for the uniform slip, we only need rake-parallel component
                        grn_ = grn[:,0]
                        grn_ = grn_.reshape((grn_.size,1))#keep 2D shape  

                        slip_tmp = slip[i].reshape(1,1)
                        model_pre = model_pre + grn_.dot(slip_tmp)#update model predictions based on source i
                        #pdb.set_trace()
                    objfnllikeli,resdata = likelinew_new(model_pre,datavec,insar_cov) 
                
                
                # pdb.set_trace()
                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value

        if data[1] is not None: #yes, we have gnss data  
            num_dataset = len(data[1])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[1][i])

                GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path) 
                numdata    = GNSSdisp.size      
                    
                sigma      = 10**model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again

                #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    # pdb.set_trace()
                    gnss_cov = np.load(cov_path)
                    # pdb.set_trace()
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    gnss_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                # we use a different method with SAR data but there methods are equal? 2025/03/20
                #calculate data likelihood for source parameters
                if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake_c,nu)
                if green_flag == 2:
                    grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake_c,green_store,store_id,velo_file_)
                # if NaN exists
                index = np.where(np.isnan(grn))
                grn[index] = 0

                #for the uniform slip, we only need rake-parallel component
                #So we reorganize the design matrix of Green's functions according to the rake of each plane
                #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # for a unit slip:
                unit_strike_vec = np.cos(np.deg2rad(rake))
                unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip
                
                #now produce new design matrix of Green's function
                G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec

                objfnllikeli,resdata = likelinew(slip,G,datavec,gnss_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value
        if data[2] is not None: #yes, we have levelling data  
            num_dataset = len(data[2])
            for i in range(num_dataset):
                data_path =  home + '/' + str(data[2][i]) 

                Levelcoord,Leveldisp = get_static_level(data_path)
                numdata     = Leveldisp.size
     
                sigma       = model[sigma_index]
                sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again 

               #if the data convariance matrix is availuable
                if data_cov[1] is not None:
                    #read InSAR data covariance matrix, *.npy
                    cov_path = home + '/' + str(data_cov[1][i])
                    level_cov = np.load(cov_path)
                else:
                    #if covariance matrix is not set, we assign an identity matrix
                    W = np.ones(numdata)
                    level_cov = np.diag(W)
                #Note! different planes have variable rakes
                #We compute the Green's function at rake = 0 and 90; O degree means pure strike-slip, 90 degree means thrust-slip
                rake_c = 0
                #calculate data likelihood for source parameters
                if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_level_rect_cutde(Levelcoord,Leveldisp,trired,p,q,r,rake,nu)
                if green_flag == 2:
                    grn,datavec = grn_fun_level_rect_store(Levelcoord,Leveldisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                # if NaN exists
                index = np.where(np.isnan(grn))
                grn[index] = 0
                #for the uniform slip, we only need rake-parallel component
                #So we reorganize the design matrix of Green's functions according to the rake of each plane
                #e.g., in case of two planes, [Slip1_strike; Slip2_strike] [Slip1_dip;  Slip2_dip]
                # for a unit slip:
                unit_strike_vec = np.cos(np.deg2rad(rake))
                unit_dip_vec    = np.sin(np.deg2rad(rake))
                
                grn_strike = grn[:,0:slip.size]           #get Green's functions for strike-slip
                grn_dip    = grn[:,slip.size:slip.size*2] #get Green's functions for dip-slip
                
                #now produce new design matrix of Green's function
                G = grn_strike*unit_strike_vec + grn_dip*unit_dip_vec
                    
                objfnllikeli,resdata = likelinew(slip,G,datavec,level_cov)

                #obtain log of posterior
                log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                log_posterior_value = log_posterior_value + log_value                   
    # pdb.set_trace()
    pdf = np.float64(log_posterior_value)
    return pdf      
    
    

def posterior_a_nonplanar_source_sd(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file,segment_coord,maxdep,disct_z,main_rake):
    '''
    This designs a posterior function for a non-planar source, where slip parameters are integrated.
    The non-planar geometry is controlled by coefficients of polynomials
    13/09/2025
    IN:
        model: geometry parameters and hyperparameters
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio   
        velo_file: the velocity structure file   
        segment_coord: coordinates of segments
        maxdep: the depth for the bottom edge of the fault
        disct_z: numbers for discretizing fault along dip
        main_rake: the average slip direction 

    OUT:
        a value of the posterior function for source parameters given observations

    '''
    from foward_model import grn_fun_InSAR_tri_cutde
    from foward_model import grn_fun_InSAR_tri_store
 
    from foward_model import grn_fun_GNSS_tri_cutde
    from foward_model import grn_fun_GNSS_tri_store
 
    from foward_model import grn_fun_level_tri_cutde
    from foward_model import grn_fun_level_tri_store

    from geometry import makemesh_masterfault

    from math import radians
    import math
    import numpy as np
    import pdb
    # get model parameters that we want to get
    ###########
    # a non-planar fault has 4 geometry parameters
    # now we frist get these 4 parameters
    geo_para    = model[0:4]
   

    ########### 
    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    
    #Global parameters
    log_posterior_value = 0
    sigma_index     = 4 #sigma parmeters begin from index 4
    

    ########### compute geometry for non-planar fault
    #get segment divisions
    surf_trace = read_surf_segment_with_third_column(segment_coord)
    # surf_trace = read_seg_coord(segment_coord)
    # pdb.set_trace()
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,geo_para,surf_trace,disct_z) 
    
       
    ########### after modeling fault geometry, we can calculate the design matrix of Green's functions
    #we can not evaluate the plausibility of parameter based the moment magnitude prior, as slip parameter is unknown
    #
    #below, we assemble the combined vector of all data sets and the combined matrix of Green's functions
    #initialize empty vectors
    d_com = np.empty((0, 1))
    G_com = np.empty((0, 0))
    
    data = data_use
 
    if data[0] is not None: #yes, we have insar data
        num_dataset = len(data[0]) # how many insar datasets we have
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[0][i])
                    
            InSARdata  =  get_InSAR_LOS_data(data_path)
            InSARcoord = InSARdata[:,0:3]
            InSARvec   = InSARdata[:,3:6]
            InSARlos   = InSARdata[:,6]
                
            numdata    = InSARdata.shape[0]
                
            sigma      = 10**model[sigma_index]
            sigma_s    = sigma**0.5

            sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
                    
            #if the data convariance matrix is availuable
            if data_cov[0] is not None:
                #read InSAR data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[0][i])
                insar_cov = np.load(cov_path)
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                insar_cov = np.diag(W)
            
            #calculate data vector and Green's functions for each data set
            if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                grn,datavec = grn_fun_InSAR_tri_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,main_rake,0.25)
            if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                grn,datavec = grn_fun_InSAR_tri_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,main_rake,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0
            
            #assemble G and d
            # Cholesky decomposition: C = K × Kᵀ
            K  = np.linalg.cholesky(insar_cov)
            K_ = sigma_s*K
            # W  = np.linalg.cholesky(K_)#？
            W  = np.linalg.inv(K_)#1/sigma_s*inv(K)

            Wd = W @ datavec
            WG = W @ grn
            
            #combine
            if d_com.size == 0:
                d_com = Wd
            else:
                d_com = np.vstack((d_com,WG))
            
            if G_com.size == 0:
                G_com = WG
            else:
                G_com = np.vstack((G_com,WG))
            # compute the posteior for the sigma parameters and the data covariance matrix,i.e., yita function
            # we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            log_posterior_value = log_posterior_value + log_value

    if data[1] is not None: #yes, we have gnss data  
        num_dataset = len(data[1])
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[1][i])

            GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path) 
            numdata    = GNSSdisp.size      
                    
            sigma       = 10**model[sigma_index]
            sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again
            sigma_s     = sigma**0.5

            #if the data convariance matrix is availuable
            if data_cov[1] is not None:
                #read InSAR data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[1][i])
                # pdb.set_trace()
                gnss_cov = np.load(cov_path)
                # pdb.set_trace()
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                gnss_cov = np.diag(W)
            #calculate data vector and Green's functions for each data set
            if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                grn,datavec = grn_fun_GNSS_tri_cutde(GNSScoord,GNSSdisp,trired,p,q,r,main_rake,nu)
            if green_flag == 2:
                grn,datavec = grn_fun_GNSS_tri_store(GNSScoord,GNSSdisp,trired,p,q,r,main_rake,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0
            # assemble G and d
            # Cholesky decomposition: C = K × Kᵀ
            K  = np.linalg.cholesky(gnss_cov)
            K_ = sigma_s * K
            W  = np.linalg.inv(K_)
            # W  = np.linalg.cholesky(K_)

            Wd = W @ datavec
            WG = W @ grn
           
            #combine
            if d_com.size == 0:
                d_com = Wd
            else:
                d_com = np.vstack((d_com,WG))
                
            if G_com.size == 0:
                G_com = WG
            else:
                G_com = np.vstack((G_com,WG))
            # pdb.set_trace()
            # compute the posteior for the sigma parameters and the data covariance matrix
            #  we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            log_posterior_value = log_posterior_value + log_value
          

    if data[2] is not None: #yes, we have levelling data  
        num_dataset = len(data[2])
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[2][i]) 

            Levelcoord,Leveldisp = get_static_level(data_path)
            numdata     = Leveldisp.size
     
            sigma       = model[sigma_index]
            sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again 
            sigma_s     = sigma**0.5

            #if the data convariance matrix is availuable
            if data_cov[2] is not None:
                #read data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[1][i])
                level_cov = np.load(cov_path)
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                level_cov = np.diag(W)

            #calculate data vector and Green's functions for each data set
            if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_level_tri_cutde(Levelcoord,Leveldisp,trired,p,q,r,main_rake,nu)
            if green_flag == 2:
                grn,datavec = grn_fun_level_tri_store(Levelcoord,Leveldisp,trired,p,q,r,main_rake,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0
                
            # assemble G and d
            # Cholesky decomposition: C = K × Kᵀ
            K  = np.linalg.cholesky(level_cov)
            K_ = sigma_s*K
            W = np.linalg.cholesky(K_)

            Wd = W @ datavec
            WG = W @ grn
            
            #combine
            if d_com.size == 0:
                d_com = Wd
            else:
                d_com = np.vstack((d_com,WG))
                
            if G_com.size == 0:
                G_com = WG
            else:
                G_com = np.vstack((G_com,WG))
            # compute the posteior for the sigma parameters and the data covariance matrix
            #  we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            log_posterior_value = log_posterior_value + log_value


    #introduce laplacian prior    
    laplac,ltl = slipprior_laplac(trired,p,q,r)
    # #get Laplacian smoothing matrix
    # L = laplacian(trired,p,q,r)
    # #because we have two types of slip components,we  need a L*2  matrix
    # P1 = np.hstack((L,np.zeros(L.shape)))
    # P2 = np.hstack((np.zeros(L.shape),L))
    # laplac = np.vstack((P1,P2))
    
    alpha_index= sigma_index # the alpha parameter ranks after the sigma parameters
    alpha      = 10**model[alpha_index]
    alpha_s    = alpha**0.5
    WL         = 1/alpha_s*laplac
    
    #incorporate Laplacian smoothing matrix into G
    G_com      = np.vstack((G_com,WL))
    #create virtual observations, the vector of 0 elements
    zero_vec   = np.zeros((WL.shape[0],1))
    d_com      = np.vstack((d_com,zero_vec))

    #now,we can get least squares estimater of slip paramters
    m, residuals, rank, s = solve_least_squares(G_com, d_com)       
    # pdb.set_trace()
    # print(m)
    
    # # reject  condition 1:
    if np.isnan(m).any() or np.isnan(residuals).any() or np.isnan(G_com).any():
        log_posterior_value = -9e15 
        return log_posterior_value
    
    # pdb.set_trace()
    numpatch = trired.shape[0]#number of TDEs, K
    #  reject condition 2: 
    #if there are any negative elements in rake parallel component, the probability should be set to zero
    if any(x<-0.5 for x in m[0:numpatch]):
        log_posterior_value = -9e15
        return log_posterior_value
    
    #  reject condition 3:
    #after estimating slip parameter, we can also calculate the moment magnitude of the source parameters
    #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate pdf
    m_para = m[0:numpatch]#slip component parallel the main rake
    m_perp = m[numpatch:numpatch*2]#slip component perpendicular the main rake
    m_all  = np.sqrt(m_para**2+m_perp**2)
    momentmag = calc_moment(trired,p,q,r,m_all,velo_file_)#calculate the moment magnitude
    # Mw = momentmag[0]
    if momentmag < Mw_prior-1 or momentmag > Mw_prior+1:
        log_posterior_value = -9e15  
        return log_posterior_value #this magnitude is not reasonable, return this value and end function 

    # if pass the reject condition, we can compute log of posterior
    
    # the computation of np.linalg.det(G_com.T @ G_com) can be wrong
    # det_value = np.linalg.det(G_com.T @ G_com)
    GtG = G_com.T @ G_com

    try:
        # Cholesky decomposition: A = LLT
        # log[det(A)]=2*sum(log(det(L)))
        log_det_ltl = 2*np.sum(np.log10(np.diag(np.linalg.cholesky(ltl))))
        log_det_GtG = 2*np.sum(np.log10(np.diag(np.linalg.cholesky(GtG))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        log_posterior_value =  -9e15
    else:
        A1 = - 0.5*log_det_GtG # 
        A2 = - numpatch*np.log10(2*math.pi*alpha)+0.5*log_det_ltl # compute the log posteior for the alpha parameter and the laplacian matrix,i.e., yita function
        A3 = -0.5*residuals[0]*np.log10(math.exp(1)) # the log posterior for Umin fuction
        C =  numpatch*np.log10(2*math.pi)# const part
        # print(residuals)
        # print(A1)
        # print(A2)
        # print(A3)
        # print(C)
        log_posterior_value = A1+A2+A3+C+ log_posterior_value # the complete posterior 

    # # print(det_value)
    # if det_value == 0 or np.isclose(det_value, 0) or check_parameters(det_value):
    #     log_posterior_value = -9e15
    #     return log_posterior_value
    # else:
    #     log_posterior_value = -0.5*residuals[0]*np.log10(math.exp(1)) + numpatch*np.log10(2*math.pi)\
    #     - 0.5*np.log10(det_value) + log_posterior_value

    # #finally check 
    # if check_parameters(log_posterior_value):
    #     pdf = np.float64(log_posterior_value)
    # else:
    #     pdf = -9e15
    pdf = np.float64(log_posterior_value)
    return pdf

def posterior_a_nonplanar_source_sd_i(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file,segment_coord,maxdep,disct_z,main_rake,epi_coords):
    '''
    This designs a posterior function for a non-planar source, where slip parameters are integrated.
    The non-planar geometry is controlled by coefficients of polynomials
    13/09/2025
    !!!Specially, coordinates of the fault center are given under WGS84 system
    25/01/2026
    IN:
        model: geometry parameters and hyperparameters
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio   
        velo_file: the velocity structure file   
        segment_coord: coordinates of segments
        maxdep: the depth for the bottom edge of the fault
        disct_z: numbers for discretizing fault along dip
        main_rake: the average slip direction 

    OUT:
        a value of the posterior function for source parameters given observations
    '''
    from foward_model import grn_fun_InSAR_tri_cutde
    from foward_model import grn_fun_InSAR_tri_store
 
    from foward_model import grn_fun_GNSS_tri_cutde
    from foward_model import grn_fun_GNSS_tri_store
 
    from foward_model import grn_fun_level_tri_cutde
    from foward_model import grn_fun_level_tri_store

    from geometry import makemesh_masterfault

    from math import radians
    import math
    import numpy as np
    import utm
    import pdb

    # get UMT zones based on the epicenter coordinates
    epi_easting, epi_northing, zone_num, zone_letter = utm.from_latlon(*epi_coords)
    
    # get model parameters that we want to get
    ###########
    # a non-planar fault has 4 geometry parameters
    # now we frist get these 4 parameters
    geo_para    = model[0:4]
   

    ########### 
    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    
    #Global parameters
    log_posterior_value = 0
    sigma_index     = 4 #sigma parmeters begin from index 4
    
    
    ########### compute geometry for non-planar fault
    #get segment divisions
    surf_trace = read_surf_segment_with_third_column(segment_coord)
    #convert into UTM coordinate
    surf_trace_utm = convert_to_utm_with_specified_zone_epi(surf_trace[:,0:3], epi_easting, epi_northing,zone_num, zone_letter)
    

    # surf_trace = read_seg_coord(segment_coord)
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,geo_para,surf_trace_utm,disct_z)
    
     
    # for the 2015 Gorkha earthquae, we added below conditions to reject unreasonable geometry
    # if values of p or q exceed 500, this geometry is rejected
    if np.any(np.abs(p)>500) or np.any(np.abs(q)>500):
        log_posterior_value = -9e15
        return log_posterior_value   
    
    ########### after modeling fault geometry, we can calculate the design matrix of Green's functions
    #we can not evaluate the plausibility of parameter based the moment magnitude prior, as slip parameter is unknown
    #
    #below, we assemble the combined vector of all data sets and the combined matrix of Green's functions
    #initialize empty vectors
    d_com = np.empty((0, 1))
    G_com = np.empty((0, 0))
    
    data = data_use
 
    if data[0] is not None: #yes, we have insar data
        num_dataset = len(data[0]) # how many insar datasets we have
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[0][i])
                    
            InSARdata  =  get_InSAR_LOS_data(data_path)
            # InSARcoord = InSARdata[:,0:3]
            InSARcoord = convert_to_utm_with_specified_zone_epi(InSARdata[:,0:3], epi_easting, epi_northing,zone_num, zone_letter)

            InSARvec   = InSARdata[:,3:6]
            InSARlos   = InSARdata[:,6]
                
            numdata    = InSARdata.shape[0]
                
            sigma      = 10**model[sigma_index]
            sigma_s    = sigma**0.5
            
            sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
                    
            #if the data convariance matrix is availuable
            if data_cov[0] is not None:
                #read InSAR data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[0][i])
                insar_cov = np.load(cov_path)
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                insar_cov = np.diag(W)
            
            #calculate data vector and Green's functions for each data set
            if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                # pdb.set_trace()
                grn,datavec = grn_fun_InSAR_tri_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,main_rake,0.25)
                
            if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                # pdb.set_trace()
                grn,datavec = grn_fun_InSAR_tri_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,main_rake,green_store,store_id,velo_file_)
                
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0
            
            #assemble G and d
            # Cholesky decomposition: C = K × Kᵀ
            K  = np.linalg.cholesky(insar_cov)
            K_ = sigma_s*K
            # W  = np.linalg.cholesky(K_)#？
            W  = np.linalg.inv(K_)#1/sigma_s*inv(K)
             
            Wd = W @ datavec
            # Wd_ = W.dot(datavec)
            WG = W @ grn
            
            #combine
            if d_com.size == 0:
                d_com = Wd
            else:
                d_com = np.vstack((d_com,Wd))
            
            if G_com.size == 0:
                G_com = WG
            else:
                G_com = np.vstack((G_com,WG))
            # compute the posteior for the sigma parameters and the data covariance matrix,i.e., yita function
            # we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            # print(log_value)
            log_posterior_value = log_posterior_value + log_value
            # pdb.set_trace()
            

    if data[1] is not None: #yes, we have gnss data  
        num_dataset = len(data[1])
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[1][i])

            GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path)
            GNSScoord = convert_to_utm_with_specified_zone_epi(GNSScoord, epi_easting, epi_northing,zone_num, zone_letter)

            numdata    = GNSSdisp.size      
                    
            sigma       = 10**model[sigma_index]
            sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again
            sigma_s     = sigma**0.5

            #if the data convariance matrix is availuable
            if data_cov[1] is not None:
                #read InSAR data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[1][i])
                # pdb.set_trace()
                gnss_cov = np.load(cov_path)
                # pdb.set_trace()
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                gnss_cov = np.diag(W)
            #calculate data vector and Green's functions for each data set
            if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                
                grn,datavec = grn_fun_GNSS_tri_cutde(GNSScoord,GNSSdisp,trired,p,q,r,main_rake,nu)
                
            if green_flag == 2:
                grn,datavec = grn_fun_GNSS_tri_store(GNSScoord,GNSSdisp,trired,p,q,r,main_rake,green_store,store_id,velo_file_)
                
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0
            # assemble G and d
            # Cholesky decomposition: C = K × Kᵀ
            K  = np.linalg.cholesky(gnss_cov)
            K_ = sigma_s * K
            W  = np.linalg.inv(K_)
            # W  = np.linalg.cholesky(K_)

            Wd = W @ datavec
            WG = W @ grn
           
            #combine
            if d_com.size == 0:
                d_com = Wd
            else:
                d_com = np.vstack((d_com,Wd))
                
            if G_com.size == 0:
                G_com = WG
            else:
                G_com = np.vstack((G_com,WG))
            # pdb.set_trace()
            # compute the posteior for the sigma parameters and the data covariance matrix
            #  we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            # print(log_value)
            log_posterior_value = log_posterior_value + log_value
          

    if data[2] is not None: #yes, we have levelling data  
        num_dataset = len(data[2])
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[2][i]) 

            Levelcoord,Leveldisp = get_static_level(data_path)
            Levelcoord = convert_to_utm_with_specified_zone_epi(Levelcoord, epi_easting, epi_northing,zone_num, zone_letter)

            numdata     = Leveldisp.size
     
            sigma       = model[sigma_index]
            sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again 
            sigma_s     = sigma**0.5
            
            
            #if the data convariance matrix is availuable
            if data_cov[2] is not None:
                #read data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[1][i])
                level_cov = np.load(cov_path)
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                level_cov = np.diag(W)

            #calculate data vector and Green's functions for each data set
            if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_level_tri_cutde(Levelcoord,Leveldisp,trired,p,q,r,main_rake,nu)
            if green_flag == 2:
                grn,datavec = grn_fun_level_tri_store(Levelcoord,Leveldisp,trired,p,q,r,main_rake,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0
                
            # assemble G and d
            # Cholesky decomposition: C = K × Kᵀ
            K  = np.linalg.cholesky(level_cov)
            K_ = sigma_s*K
            W = np.linalg.cholesky(K_)

            Wd = W @ datavec
            WG = W @ grn
            
            #combine
            if d_com.size == 0:
                d_com = Wd
            else:
                d_com = np.vstack((d_com,Wd))
                
            if G_com.size == 0:
                G_com = WG
            else:
                G_com = np.vstack((G_com,WG))
            # compute the posteior for the sigma parameters and the data covariance matrix
            #  we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K)))
            log_posterior_value = log_posterior_value + log_value


    #introduce laplacian prior    
    laplac,ltl = slipprior_laplac(trired,p,q,r)
    
    # #get Laplacian smoothing matrix
    # L = laplacian(trired,p,q,r)
    # #because we have two types of slip components,we  need a L*2  matrix
    # P1 = np.hstack((L,np.zeros(L.shape)))
    # P2 = np.hstack((np.zeros(L.shape),L))
    # laplac = np.vstack((P1,P2))
    
    alpha_index= sigma_index # the alpha parameter ranks after the sigma parameters
    alpha      = 10**model[alpha_index]
    alpha_s    = alpha**0.5
    WL         = 1/alpha_s*laplac
    
    #incorporate Laplacian smoothing matrix into G
    G_com      = np.vstack((G_com,WL))
    #create virtual observations, the vector of 0 elements
    zero_vec   = np.zeros((WL.shape[0],1))
    d_com      = np.vstack((d_com,zero_vec))

    #now,we can get least squares estimater of slip paramters
    m, residuals, rank, s = solve_least_squares(G_com, d_com)       
    
    # # print(m)
    #####output slip parameters for plot######
    output_path  = "/Users/weiguoguang/Desktop/GeoBIT_v1/Non_planar_fault_inversion/run_synthetic_case_a_nonplanr_souce_discarding_slip_Nepal_EQ/inversion_with_GF_store/taiyi_result/sample1000_100_v2_no_Mw/stage22/m_solution.txt"  # path to save
    output_path2 = "/Users/weiguoguang/Desktop/GeoBIT_v1/Non_planar_fault_inversion/run_synthetic_case_a_nonplanr_souce_discarding_slip_Nepal_EQ/inversion_with_GF_store/taiyi_result/sample1000_100_v2_no_Mw/stage22/G_com.txt"  # path to save
    output_path3 = "/Users/weiguoguang/Desktop/GeoBIT_v1/Non_planar_fault_inversion/run_synthetic_case_a_nonplanr_souce_discarding_slip_Nepal_EQ/inversion_with_GF_store/taiyi_result/sample1000_100_v2_no_Mw/stage22/d_com.txt"  # path to save
    
    save_vector_to_file(m, output_path, header=None)

    np.savetxt(output_path2, G_com)
    np.savetxt(output_path3, d_com)
    # save_vector_to_file(d_com, output_path3, header=None)
    # pdb.set_trace()  # disabled for the public release

    # # **********reject  condition 1***********:
    if np.isnan(m).any() or np.isnan(residuals).any() or np.isnan(G_com).any():
        log_posterior_value = -9e15 
        return log_posterior_value
    
    numpatch = trired.shape[0]#number of TDEs, K
    
    # #  ***********reject condition 2*********: 
    # if there are any negative elements in rake parallel component, the probability should be set to zero
    if any(x<-2 for x in m[0:numpatch]):
        log_posterior_value = -9e15
        return log_posterior_value
    
    #  ***********reject condition 3***********:
    #after estimating slip parameter, we can also calculate the moment magnitude of the source parameters
    #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate pdf
    m_para = m[0:numpatch]#slip component parallel the main rake
    m_perp = m[numpatch:numpatch*2]#slip component perpendicular the main rake
    m_all  = np.sqrt(m_para**2+m_perp**2)
    momentmag = calc_moment(trired,p,q,r,m_all,velo_file_)#calculate the moment magnitude
    # Mw = momentmag[0]
    if momentmag < Mw_prior-0.5 or momentmag > Mw_prior+0.5:
        log_posterior_value = -9e15  
        return log_posterior_value #this magnitude is not reasonable, return this value and end function 
    
    # if pass the reject condition, we can compute log of posterior
    


    # the computation of np.linalg.det(G_com.T @ G_com) can be wrong
    # det_value = np.linalg.det(G_com.T @ G_com)
    GtG = G_com.T @ G_com

    try:
        # Cholesky decomposition: A = LLT
        # log[det(A)]=2*sum(log(det(L)))
        log_det_ltl = 2*np.sum(np.log10(np.diag(np.linalg.cholesky(ltl))))
        log_det_GtG = 2*np.sum(np.log10(np.diag(np.linalg.cholesky(GtG))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        log_posterior_value =  -9e15
    else:
        A1 = -0.5*log_det_GtG # 
        A2 = -numpatch*np.log10(2*math.pi*alpha)+0.5*log_det_ltl # compute the log posteior for the alpha parameter and the laplacian matrix,i.e., yita function
        
        A3 = -0.5*residuals[0]*np.log10(math.exp(1)) # the log posterior for Umin fuction

        C  =  numpatch*np.log10(2*math.pi)# const part
        #add a magnitude prior
        sigma_M = 0.01 #
        D =  -1/2*np.log10(sigma_M)-(1/(2*sigma_M))*(momentmag-Mw_prior)*(momentmag-Mw_prior)*(np.log10(math.exp(1)))
        # print(A1)
        # print(A2)
        # print(A3)
        # print(residuals)
        # print(A1)
        # print(A2)
        # print(A3)
        # print(C)
        log_posterior_value = A1+A2+A3+C+D+log_posterior_value # the complete posterior 

    # # print(det_value)
    # if det_value == 0 or np.isclose(det_value, 0) or check_parameters(det_value):
    #     log_posterior_value = -9e15
    #     return log_posterior_value
    # else:
    #     log_posterior_value = -0.5*residuals[0]*np.log10(math.exp(1)) + numpatch*np.log10(2*math.pi)\
    #     - 0.5*np.log10(det_value) + log_posterior_value

    # #finally check 
    # if check_parameters(log_posterior_value):
    #     pdf = np.float64(log_posterior_value)
    # else:
    #     pdf = -9e15
    pdf = np.float64(log_posterior_value)
    return pdf


def posterior_a_nonplanar_source(model,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file,segment_coord,maxdep,disct_z,main_rake):
    '''
    This designs a posterior function for a non-planar source, where geometry and slip parameters are all samples.
    The non-planar geometry is controlled by coefficients of polynomials
    27/12/2025
    IN:
        model: geometry parameters and hyperparameters
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio   
        velo_file: the velocity structure file   
        segment_coord: coordinates of segments
        maxdep: the depth for the bottom edge of the fault
        disct_z: numbers for discretizing fault along dip
        main_rake: the average slip direction 

    OUT:
        a value of the posterior function for source parameters given observations

    '''
    from foward_model import grn_fun_InSAR_tri_cutde
    from foward_model import grn_fun_InSAR_tri_store
 
    from foward_model import grn_fun_GNSS_tri_cutde
    from foward_model import grn_fun_GNSS_tri_store
 
    from foward_model import grn_fun_level_tri_cutde
    from foward_model import grn_fun_level_tri_store

    from geometry import makemesh_masterfault

    from math import radians
    import math
    import numpy as np
    import pdb
    # get model parameters that we want to get
    ###########
    # a non-planar fault has 4 geometry parameters
    # now we frist get these 4 parameters
    geo_para    = model[0:4]
    ########### 
    if velo_file is  None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file
    
    #Global parameters
    log_posterior_value = 0
    
    

    ########### compute geometry for non-planar fault
    #get segment divisions
    surf_trace = read_surf_segment_with_third_column(segment_coord)
    # surf_trace = read_seg_coord(segment_coord)
    # pdb.set_trace()
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,geo_para,surf_trace,disct_z) 
    numpatch = trired.shape[0]#number of TDEs, K
    # then we get slip parameters
    m = model[4:2*numpatch+4]
    m_para     = m[0:numpatch]#slip component parallel the main rake
    m_perp     = m[numpatch:numpatch*2]#slip component perpendicular the main rake
    m_all      = np.sqrt(m_para**2+m_perp**2)
    
    ######## quickly check parameters
    #after obtaining slip parameter, we can also calculate the moment magnitude of the source parameters
    #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate pdf
    momentmag = calc_moment(trired,p,q,r,m_all,velo_file_)#calculate the moment magnitude
    # Mw = momentmag[0]
    if momentmag < Mw_prior-1 or momentmag > Mw_prior+1:
        log_posterior_value = -9e15  
        return log_posterior_value #this magnitude is not reasonable, return this value and end function 
       
    ########### after obtaining geometry and slip parameters, we can calculate likelihood for each dataset
    sigma_index     = 4 + 2*numpatch #sigma parmeters begin after index geoemtry and slip
    data = data_use 
    if data[0] is not None: #yes, we have insar data
        num_dataset = len(data[0]) # how many insar datasets we have
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[0][i])
                    
            InSARdata  =  get_InSAR_LOS_data(data_path)
            InSARcoord = InSARdata[:,0:3]
            InSARvec   = InSARdata[:,3:6]
            InSARlos   = InSARdata[:,6]
                
            numdata    = InSARdata.shape[0]
                
            sigma      = 10**model[sigma_index]
            sigma_s    = sigma**0.5

            sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
                    
            #if the data convariance matrix is availuable
            if data_cov[0] is not None:
                #read InSAR data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[0][i])
                insar_cov = np.load(cov_path)
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                insar_cov = np.diag(W)
            
            #calculate data vector and Green's functions for each data set
            if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                grn,datavec = grn_fun_InSAR_tri_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,main_rake,0.25)
            if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                grn,datavec = grn_fun_InSAR_tri_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,main_rake,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0
            
            numdata = datavec.size # number of data points
            #pdb.set_trace()
            objfnllikeli,resdata = likelinew(m,grn,datavec,insar_cov)
            
            K  = np.linalg.cholesky(insar_cov)
            # compute the posteior for the sigma parameters and the data covariance matrix,i.e., yita function
            # we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K))) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
            log_posterior_value = log_posterior_value + log_value

            

    if data[1] is not None: #yes, we have gnss data  
        num_dataset = len(data[1])
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[1][i])

            GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path) 
            numdata    = GNSSdisp.size      
                    
            sigma       = 10**model[sigma_index]
            sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again
            sigma_s     = sigma**0.5

            #if the data convariance matrix is availuable
            if data_cov[1] is not None:
                #read InSAR data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[1][i])
                # pdb.set_trace()
                gnss_cov = np.load(cov_path)
                # pdb.set_trace()
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                gnss_cov = np.diag(W)
            #calculate data vector and Green's functions for each data set
            if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                grn,datavec = grn_fun_GNSS_tri_cutde(GNSScoord,GNSSdisp,trired,p,q,r,main_rake,nu)
            if green_flag == 2:
                grn,datavec = grn_fun_GNSS_tri_store(GNSScoord,GNSSdisp,trired,p,q,r,main_rake,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0

            numdata = datavec.size # number of data points
            #pdb.set_trace()
            objfnllikeli,resdata = likelinew(m,grn,datavec,gnss_cov)
            
            K  = np.linalg.cholesky(gnss_cov)
            # compute the posteior for the sigma parameters and the data covariance matrix,i.e., yita function
            # we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K))) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
            log_posterior_value = log_posterior_value + log_value            
          

    if data[2] is not None: #yes, we have levelling data  
        num_dataset = len(data[2])
        for i in range(num_dataset):
            data_path =  home + '/' + str(data[2][i]) 

            Levelcoord,Leveldisp = get_static_level(data_path)
            numdata     = Leveldisp.size
     
            sigma       = model[sigma_index]
            sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again 
            sigma_s     = sigma**0.5

            #if the data convariance matrix is availuable
            if data_cov[2] is not None:
                #read data covariance matrix, *.npy
                cov_path = home + '/' + str(data_cov[1][i])
                level_cov = np.load(cov_path)
            else:
                #if covariance matrix is not set, we assign an identity matrix
                W = np.ones(numdata)
                level_cov = np.diag(W)

            #calculate data vector and Green's functions for each data set
            if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                    grn,datavec = grn_fun_level_tri_cutde(Levelcoord,Leveldisp,trired,p,q,r,main_rake,nu)
            if green_flag == 2:
                grn,datavec = grn_fun_level_tri_store(Levelcoord,Leveldisp,trired,p,q,r,main_rake,green_store,store_id,velo_file_)
            # if NaN exists
            index = np.where(np.isnan(grn))
            grn[index] = 0
                
            numdata = datavec.size # number of data points
            #pdb.set_trace()
            objfnllikeli,resdata = likelinew(m,grn,datavec,level_cov)
            
            K  = np.linalg.cholesky(level_cov)
            # compute the posteior for the sigma parameters and the data covariance matrix,i.e., yita function
            # we can compute the Determinant with the Cholesky decomposition result,K
            log_value           =  -numdata/2*np.log10(2*math.pi*sigma) - np.sum(np.log10(np.diag(K))) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
            log_posterior_value = log_posterior_value + log_value 

    
    #introduce laplacian prior    
    obfnslip,ltl = slipprior(trired,p,q,r,m)
    alpha_index= sigma_index # the alpha parameter ranks after the sigma parameters
    alpha      = 10**model[alpha_index]


    # # reject  condition 1:
    if np.isnan(obfnslip).any():
        log_posterior_value = -9e15 
        return log_posterior_value
    
    # if pass the reject condition, we can compute log of posterior
    try:
        # Cholesky decomposition: A = LLT
        # log[det(A)]=2*sum(log(det(L)))
        log_det_ltl = 2*np.sum(np.log10(np.diag(np.linalg.cholesky(ltl))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        log_posterior_value =  -9e15
    else:
        #for lapalcian prior comsttrains
        B1 = -numpatch/2*np.log10(alpha)+log_det_ltl - (1/(2*alpha))*obfnslip*(np.log10(math.exp(1)))
        # print(residuals)
        # print(A1)
        # print(A2)
        # print(A3)
        # print(C)
        log_posterior_value = B1 + log_posterior_value # the complete posterior 

    # # print(det_value)
    # if det_value == 0 or np.isclose(det_value, 0) or check_parameters(det_value):
    #     log_posterior_value = -9e15
    #     return log_posterior_value
    # else:
    #     log_posterior_value = -0.5*residuals[0]*np.log10(math.exp(1)) + numpatch*np.log10(2*math.pi)\
    #     - 0.5*np.log10(det_value) + log_posterior_value

    # #finally check 
    # if check_parameters(log_posterior_value):
    #     pdf = np.float64(log_posterior_value)
    # else:
    #     pdf = -9e15
    pdf = np.float64(log_posterior_value)
    return pdf        







def posterior_Nepal_Himalaya_geometry(model_dip,model_strike,CO_hyperparameters,IN_hyperparameter,home,data_use,data_cov,Mw_prior,green_flag,green_store,store_id,nu,velo_file):

    '''
    02/04/2024
    This designs a posterior function for Nepal Himalaya geometry
    Note: for a given fault geometry, slips or slip rates are calculated by least square inversion
    
    IN:
        model_dip: parameters of modeling along-dip variations
        model_strike: parameters of modeling
        CO_hyperparameters: [sigma_1, ..., sigma_N, smoothing_parameter_of_coseismic_slip]
        IN_hyperparameter:  [sigma_1, ..., sigma_N, smoothing_parameter_of_interseismic_slip]
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag:  decide which way to calcuate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio   
        velo_file: the velocity structure file   
    OUT:
        a value of the posterior function for source parameters given observations
    '''
    from foward_model import grn_fun_InSAR_tri_cutde
    from foward_model import grn_fun_InSAR_tri_store
 
    from foward_model import grn_fun_GNSS_tri_cutde
    from foward_model import grn_fun_GNSS_tri_store
 
    from foward_model import grn_fun_level_tri_cutde
    from foward_model import grn_fun_level_tri_store


    from geometry import makemesh_Nepal_Himalaya

    
    from math import radians
    import math
    import numpy as np
    import pdb


    # get fault geometry parameters of a rectangular fault plane


    # (maxdep, model_angle, model_depth, model_strike, surftrace, disct_z):


    x_east        = model[0]
    y_north       = model[1]
    centri_depth  = model[2]
    strike        = model[3]
    dip           = model[4]
    length        = model[5]
    width         = model[6]
    rake   =     model[7] #unit is degree
    # rake          = radians(rake_degree)
    slip          = model[8]
    slip          = slip.reshape(1,1)#1D to 2D array
    # strike_slip   = slip*np.cos(radians(rake))
    # dip_slip      = slip*np.sin(radians(rake))
    
    velo_file_ = home + '/' + velo_file
    #Global parameters
    log_posterior_value = 0
    sigma_index     = 9#sigma parmeters begin from index 9

    #first, we need check if the fault geometry is reasonable
    #e.g, the top edge of the fault plane can not be beyond the Earth's surface,
    # pdb.set_trace()
    dh = 0.5*width*np.sin(radians(dip))
    if dh > centri_depth:
        log_posterior_value = -9e15
        return log_posterior_value # this geometry is not reasonable, return this value and end function       
    
    else: #otherwise, we can model the fault geometry
        p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source(x_east,y_north,centri_depth,strike,dip,length,width)
        #after modeling fault geometry, we can calculate the moment magnitude of the iuput source parameters
        #if the moment magnitude is much devieted from the prior Mw, we don't need to further calculate green functions
        momentmag = calc_moment_rect(trired,p,q,r,slip,velo_file_)#calculate the moment magnitude
        if momentmag < Mw_prior-1 or momentmag > Mw_prior+1:
            log_posterior_value = -9e15  
            return log_posterior_value #this magnitude is not reasonable, return this value and end function
        
        else: #otherwise, we can calculate data likeihood values of these source parameters 
            
            data = data_use
            
            if data[0] is not None: #yes, we have insar data
                num_dataset = len(data[0]) # how many insar datasets we have
                for i in range(num_dataset):
                    data_path =  home + '/' + str(data[0][i])
                    
                    InSARdata  =  get_InSAR_LOS_data(data_path)
                    InSARcoord = InSARdata[:,0:3]
                    InSARvec   = InSARdata[:,3:6]
                    InSARlos   = InSARdata[:,6]
                
                    numdata    = InSARdata.shape[0]
                
                    sigma      = 10**model[sigma_index]

                    sigma_index = sigma_index + 1 #once loops a dataset, we need increase the index again
                    
                    #if the data convariance matrix is availuable
                    if data_cov[0] is not None:
                        #read InSAR data covariance matrix, *.npy
                        cov_path = home + '/' + str(data_cov[0][i])
                        insar_cov = np.load(cov_path)
                    else:
                        #if covariance matrix is not set, we assign an identity matrix
                        W = np.ones(numdata)
                        insar_cov = np.diag(W)
                    #calculate data likelihood for source parameters
                    if green_flag == 1: #use cutde calculating Green's function in elastic half-space
                        grn,datavec = grn_fun_InSAR_rect_cutde(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,0.25)
                    if green_flag == 2:#calling Green's function store to calculate green's function of the rectangular fault plane
                        grn,datavec = grn_fun_InSAR_rect_store(InSARcoord,InSARvec,InSARlos,trired,p,q,r,rake,green_store,store_id,velo_file_)  
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    # pdb.set_trace()
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,insar_cov)
                 
                    #obtain log of posterior
                    
                    log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

            if data[1] is not None: #yes, we have gnss data  
                num_dataset = data[1].size
                for i in range(num_dataset):
                    data_path =  home + '/' + str(data[1][i])

                    GNSScoord,GNSSdisp =  get_static_GNSS_disp(data_path) 
                    numdata    = GNSSdisp.size      
                    
                    sigma      = model[sigma_index]
                    sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again

                    #if the data convariance matrix is availuable
                    if data_cov[1] is not None:
                        #read InSAR data covariance matrix, *.npy
                        cov_path = home + '/' + str(data_cov[1][i])
                        gnss_cov = np.load(cov_path)
                    else:
                        #if covariance matrix is not set, we assign an identity matrix
                        W = np.ones(numdata)
                        gnss_cov = np.diag(W)
                    
                    #calculate data likelihood for source parameters
                    if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                        grn,datavec = grn_fun_GNSS_rect_cutde(GNSScoord,GNSSdisp,trired,p,q,r,rake,nu)
                    if green_flag == 2:
                        grn,datavec = grn_fun_GNSS_rect_store(GNSScoord,GNSSdisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape

                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,gnss_cov)

                    #obtain log of posterior
                    log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value
            if data[2] is not None: #yes, we have levelling data  
                num_dataset = data[2].size
                for i in range(num_dataset):
                    data_path =  home + '/' + str(data[2][i]) 

                    Levelcoord,Leveldisp = get_static_level(data_path)
                    numdata     = Leveldisp.size
     
                    sigma       = model[sigma_index]
                    sigma_index = sigma_index +1 #once loops a dataset, we need increase the index again 

                   #if the data convariance matrix is availuable
                    if data_cov[1] is not None:
                        #read InSAR data covariance matrix, *.npy
                        cov_path = home + '/' + str(data_cov[1][i])
                        level_cov = np.load(cov_path)
                    else:
                        #if covariance matrix is not set, we assign an identity matrix
                        W = np.ones(numdata)
                        level_cov = np.diag(W)
                    #calculate data likelihood for source parameters
                    if green_flag == 1: #use cutde calculating Green's function for triangular disloction elements
                        grn,datavec = grn_fun_level_rect_cutde(Levelcoord,Leveldisp,trired,p,q,r,rake,nu)
                    if green_flag == 2:
                        grn,datavec = grn_fun_level_rect_store(Levelcoord,Leveldisp,trired,p,q,r,rake,green_store,store_id,velo_file_)
                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0
                     
                    #for the uniform slip, we only need rake-parallel component
                    grn_ = grn[:,0]
                    grn_ = grn_.reshape((grn_.size,1))#keep 2D shape
                    
                    objfnllikeli,resdata = likelinew(slip,grn_,datavec,level_cov)

                    #obtain log of posterior
                    log_value       =  -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value                   
    # pdb.set_trace()
    pdf = np.float64(log_posterior_value)
    return pdf             


            



###### below is auxiliary function
def read_seg_coord(segment_coord):
    import pdb
    #read   coordinates of discrete 
    #return coordinates of the two endpoints of each segment
    import numpy as np
    surf_trace = []
    num_seg_file = len(segment_coord) #how many segment files we have
    for i in range(0,num_seg_file):
        file_name = segment_coord[i]
        # pdb.set_trace()
        x=np.genfromtxt(file_name,usecols=0,dtype=None)
        y=np.genfromtxt(file_name,usecols=1,dtype=None)
        numseg = x.size -1
        for i in range(0,numseg):
            segment_xyz = np.zeros((2,3))
            segment_xyz[0,0] = x[i]
            segment_xyz[0,1] = y[i]
            segment_xyz[0,2] = -0.01#for simplifying
            segment_xyz[1,0] = x[i+1]
            segment_xyz[1,1] = y[i+1]
            segment_xyz[1,2] = -0.01#
            surf_trace.append(segment_xyz)
    return surf_trace


def read_seg_coord_latlon(segment_coord, zone_num, zone_letter):
    '''
    Read segment coordinates from files containing lon/lat (WGS84) and convert to UTM (km).
    This is the lat/lon version of read_seg_coord.

    IN:
        segment_coord: list of file paths, each file has two columns: lon, lat
        zone_num: UTM zone number
        zone_letter: UTM zone letter

    OUT:
        surf_trace: list of segment_xyz arrays, with coordinates in UTM (km)
    '''
    import numpy as np
    import utm

    surf_trace = []
    num_seg_file = len(segment_coord)  # how many segment files we have
    for j in range(0, num_seg_file):
        file_name = segment_coord[j]
        lon = np.genfromtxt(file_name, usecols=0, dtype=None)
        lat = np.genfromtxt(file_name, usecols=1, dtype=None)

        # Convert all lon/lat points to UTM
        num_pts = lon.size
        easting = np.zeros(num_pts)
        northing = np.zeros(num_pts)
        for k in range(num_pts):
            easting[k], northing[k], _, _ = utm.from_latlon(
                lat[k], lon[k],
                force_zone_number=zone_num,
                force_zone_letter=zone_letter
            )
        # Convert to km to be consistent with the rest of the code
        easting = easting / 1000
        northing = northing / 1000

        numseg = lon.size - 1
        for k in range(0, numseg):
            segment_xyz = np.zeros((2, 3))
            segment_xyz[0, 0] = easting[k]
            segment_xyz[0, 1] = northing[k]
            segment_xyz[0, 2] = -0.01  # for simplifying
            segment_xyz[1, 0] = easting[k + 1]
            segment_xyz[1, 1] = northing[k + 1]
            segment_xyz[1, 2] = -0.01
            surf_trace.append(segment_xyz)
    return surf_trace


def read_surf_segment_with_third_column(filename):
    """
    Read a two-column data file and add a third column with constant value -0.001.
    
    Parameters:
    filename (str): Path to the input file containing two columns of data
    
    Returns:
    numpy.ndarray: 2D array with three columns (original two columns + third column with -0.001)
    """
    import numpy as np
    # Read the original two columns from the file
    data = np.loadtxt(filename)
    
    # Get the number of rows in the original data
    num_rows = data.shape[0]
    
    # Create a column of constant values -0.001 with the same number of rows
    third_column = np.full((num_rows, 1), -0.001)
    
    # Horizontally stack the original data with the third column
    result_array = np.hstack((data, third_column))
    
    return result_array
    # Example usage:
    # result = read_surf_segment_with_third_column("surf_segment_XY")
    # print(result)

def get_InSAR_LOS_data(data_path):
    '''
    prepare InSAR los data
    '''
    import numpy as np
    # data path
    # dis_file=(c_p+'/obs_sar/'+'InSARasc')
    dis_file = data_path
    #x y z coords
    x = np.genfromtxt(dis_file,usecols=0,skip_header=0,dtype=float)
    y = np.genfromtxt(dis_file,usecols=1,skip_header=0,dtype=float)
    z = np.genfromtxt(dis_file,usecols=2,skip_header=0,dtype=float)
    #x y z  should be converted 2D array
    x = x.reshape(x.size,1)
    y = y.reshape(y.size,1)
    z = z.reshape(z.size,1)

    
    #los project vector for e n u
    e = np.genfromtxt(dis_file,usecols=3,skip_header=0,dtype=float) 
    n = np.genfromtxt(dis_file,usecols=4,skip_header=0,dtype=float)
    u = np.genfromtxt(dis_file,usecols=5,skip_header=0,dtype=float)
    # e n u should be converted 2D
    e = e.reshape(e.size,1)
    n = n.reshape(n.size,1)
    u = u.reshape(u.size,1)

    #los displacements
    los = np.genfromtxt(dis_file,usecols=6,skip_header=0,dtype=float)
    #
    los = los.reshape(los.size,1)


    InSARdata = np.hstack((x,y,z,e,n,u,los))

    return InSARdata

def get_static_GNSS_disp(data_path):
    '''
    prepare obs data
    '''
    import numpy as np
    ####
    #read obs_data
    dis_file=data_path

    #X Y Z locations of GNSS stattions
    x=np.genfromtxt(dis_file,usecols=0,skip_header=0,dtype=float)
    y=np.genfromtxt(dis_file,usecols=1,skip_header=0,dtype=float)
    z=np.genfromtxt(dis_file,usecols=2,skip_header=0,dtype=float)
    #displacement should be converted 2D array
    x=x.reshape(x.size,1)
    y=y.reshape(y.size,1)
    z=z.reshape(z.size,1)

    #3-D displacement
    dis_x=np.genfromtxt(dis_file,usecols=3,skip_header=0,dtype=float)
    dis_y=np.genfromtxt(dis_file,usecols=4,skip_header=0,dtype=float)
    dis_z=np.genfromtxt(dis_file,usecols=5,skip_header=0,dtype=float)
    #displacement should be converted 2D array
    dis_x=dis_x.reshape(dis_x.size,1)
    dis_y=dis_y.reshape(dis_y.size,1)
    dis_z=dis_z.reshape(dis_z.size,1)

    #
    subloc  = np.hstack((x,y,z))
    subdisp = np.hstack((dis_x,dis_y,dis_z))
    
    return subloc,subdisp

def get_static_level(c_p):
    '''
    prepare level obs data
    '''
    import numpy as np
    ####
    #read obs_data
    dis_file=c_p
    #the corresponding coordinates
    loc_x=np.genfromtxt(dis_file,usecols=0,skip_header=0,dtype=float)
    loc_y=np.genfromtxt(dis_file,usecols=1,skip_header=0,dtype=float)
    loc_z=np.genfromtxt(dis_file,usecols=2,skip_header=0,dtype=float)
    #coord should be converted 2D array
    loc_x=loc_x.reshape(loc_x.size,1)
    loc_y=loc_y.reshape(loc_y.size,1)
    loc_z=loc_z.reshape(loc_z.size,1)

    #vertical displacement
    dis_z=np.genfromtxt(dis_file,usecols=3,skip_header=0,dtype=float)
    #displacement should be converted 2D array
    dis_z=dis_z.reshape(dis_z.size,1)

    subloc  = np.hstack((loc_x,loc_y,loc_z))
    #subdisp = np.hstack((dis_x,dis_y,dis_z))
    subdisp = dis_z
    return subloc,subdisp







def calc_moment(trired, p, q, r, slipall,velo_file):
    '''
    calculating moment magnitude for triangular patches
    '''
    import numpy as np
    from foward_model import get_mu

    #chech the dimensional consistency
    if trired.shape[0] !=  slipall.size:
        print('calc_moment warning! Check!')

    moment = np.full_like(slipall,0)
    for i in range(0,trired.shape[0]):
        #print(i)
        x = np.zeros(3)
        y = np.zeros(3)
        z = np.zeros(3)
        x[0] = p[int(trired[i,0]),0]
        x[1] = p[int(trired[i,1]),0]
        x[2] = p[int(trired[i,2]),0]

        y[0] = q[int(trired[i,0]),0]
        y[1] = q[int(trired[i,1]),0]
        y[2] = q[int(trired[i,2]),0]

        z[0] = r[int(trired[i,0]),0]
        z[1] = r[int(trired[i,1]),0]
        z[2] = r[int(trired[i,2]),0] 

        x =  x.reshape(1,3)
        y =  y.reshape(1,3)
        z =  z.reshape(1,3)
        z_mean = -np.mean(z) #shifted to positive


        ons = np.ones(3).reshape(1,3)

        A = 0.5*np.sqrt(np.linalg.det(np.vstack((x,y,ons)))**2+np.linalg.det(np.vstack((y,z,ons)))**2+np.linalg.det(np.vstack((z,x,ons)))**2)
        Area = A*1e6
        slip = np.sqrt(slipall[i]**2)

        if velo_file is None:#we assigned an assumed rigidity
            nu = 3e10
            
        else:
            nu = get_mu(velo_file,z_mean)

        moment[i] = 3e10*Area*slip
    #pdb.set_trace()
    tot_mom = sum(moment)
    momentmag = 2*np.log10(tot_mom)/3 - 6.03
    return  momentmag

def calc_moment_rect(trired, p, q, r, slipall,velo_file):
    '''
    calculate moment magnitude for rectangular patches
    19/11/2023
    '''
    import numpy as np
    from foward_model import get_mu
    import pdb
    # pdb.set_trace()
    tot_mom = 0
    # moment = np.full_like(slipall,0)
    for i in range(0,trired.shape[0]):
        #print(i)
        x = np.zeros(4)
        y = np.zeros(4)
        z = np.zeros(4)
        x[0] = p[int(trired[i,0]),0]
        x[1] = p[int(trired[i,1]),0]
        x[2] = p[int(trired[i,2]),0]
        x[3] = p[int(trired[i,3]),0]

        y[0] = q[int(trired[i,0]),0]
        y[1] = q[int(trired[i,1]),0]
        y[2] = q[int(trired[i,2]),0]
        y[3] = q[int(trired[i,3]),0]

        z[0] = r[int(trired[i,0]),0]
        z[1] = r[int(trired[i,1]),0]
        z[2] = r[int(trired[i,2]),0]
        z[3] = r[int(trired[i,3]),0]

        x =  x.reshape(1,4)
        y =  y.reshape(1,4)
        z =  z.reshape(1,4)

        z_mean = -np.mean(z)
        
        # ons = np.ones(3).reshape(1,3)

        # A = 0.5*np.sqrt(np.linalg.det(np.vstack((x,y,ons)))**2+np.linalg.det(np.vstack((y,z,ons)))**2+np.linalg.det(np.vstack((z,x,ons)))**2)
        #0....3
        #.    .
        #1....2
        
        W = np.sqrt((x[0,0]-x[0,1])**2+(y[0,0]-y[0,1])**2+(z[0,0]-z[0,1])**2)
        L = np.sqrt((x[0,0]-x[0,3])**2+(y[0,0]-y[0,3])**2+(z[0,0]-z[0,3])**2)
        A = L*W
        
        Area = A*1e6
        slip = slipall[i]
        
        if velo_file is None:
            #we assigned an assumed rigidity
            nu = 3e10 
        else:
            nu = get_mu(velo_file,z_mean)
        moment_= nu*Area*slip
        # moment[i] = moment_[0]
        tot_mom = tot_mom + moment_
    # pdb.set_trace()
    # tot_mom = sum(moment)
    momentmag = 2*np.log10(tot_mom)/3 - 6.03
    return  momentmag

def cholesky_inverse(A):
    '''
     inverse A using Cholesky decomposition
    '''
    
    from numpy.linalg import cholesky, inv
    # Cholesky decomposition: A = L × Lᵀ
    L = cholesky(A)
    
    # inverse L 
    L_inv = inv(L)

    # A⁻¹ = (L⁻¹)ᵀ × L⁻¹
    A_inv = L_inv.T @ L_inv
    
    return A_inv

def likelinew_new(model_pre,datavector,data_cov):
    '''
    Input:
    model_pre: the vector of model predictions
    datavector: the vector of data 
    inv_cov: covariance of data
    Output:
    objfn: the value of objective function
    resdata: residuals
    '''
    from numpy import mat 
    
    #convert array into matrix
    datavector_mat = mat(datavector)
    model_pre_mat  = mat(model_pre)
    inv_cov        = cholesky_inverse(data_cov)
    inv_cov_mat = mat(inv_cov)

    resdata = datavector_mat - model_pre_mat
    objfn   = (resdata.T)*inv_cov_mat*resdata

    #convert matrix into array
    return objfn.A,resdata.A

def likelinew(model,greens,datavector,data_cov):
    import numpy as np
    from numpy import mat
    import pdb    
    model = model.reshape(model.size,1)
    datavector = datavector.reshape(datavector.size,1)
    
    #convert array into matrix
    datavector_mat = mat(datavector)
    greens_mat     = mat(greens)
    model_mat      = mat(model)
    inv_cov        = cholesky_inverse(data_cov)
    inv_cov_mat    = mat(inv_cov)
    
    # pdb.set_trace()
    #preddata = greens.dot(model)
    preddata_mat = greens_mat*model_mat
    
    resdata = preddata_mat - datavector_mat
    
    objfn = (resdata.T)*inv_cov_mat*resdata
    #resdata_T = resdata.T
    #resdata_T_invcov = resdata_T.dot(inv_cov)
    #resdata_T_invcov = np.matmul(resdata_T,inv_cov)
    #objfn =  resdata_T_invcov.dot(resdata)
    #objfn = np.matmul(resdata_T_invcov,resdata)
    
    #convert matrix into array
    return objfn.A,resdata.A

def laplacian(trired,p,q,r):
    '''
    this is translated from laplacian.m
    note, the cases when two faults interscted are also added by wei
    at most four triangles are connected
    % Note: this creates laplacian for just one strikeslip or thrust-slip
    % [laplac] = laplacian(trired,p,q,r)
    % written by Rishabh Dutta, 28Sep 2015
    % edited by Rishabh 15 Oct 2018 : using Umbrella operator (resor and maertens)
    '''
    import numpy as np

    numpar = trired.shape[0]
    #crate a laplace matrix
    laplac = np.zeros((numpar,numpar))
    
    for i in range(0,numpar):
        
        #get 3 corners of TDE and then calculate average x y z
        x = np.zeros(3)
        y = np.zeros(3)
        z = np.zeros(3)

        x[0] = p[int(trired[i,0]),0]
        x[1] = p[int(trired[i,1]),0]
        x[2] = p[int(trired[i,2]),0]

        y[0] = q[int(trired[i,0]),0]
        y[1] = q[int(trired[i,1]),0]
        y[2] = q[int(trired[i,2]),0]

        z[0] = r[int(trired[i,0]),0]
        z[1] = r[int(trired[i,1]),0]
        z[2] = r[int(trired[i,2]),0]

        centr_i = np.zeros(3)

        centr_i[0] = np.mean(x)
        centr_i[1] = np.mean(y)
        centr_i[2] = np.mean(z)
        
        indi = trired[i,:]
        
        top_point = np.count_nonzero(z)
        # now find the 3 triangles sharing the edges
        
        # share 1st corners is in following patches: 
        firedge = np.mod(np.where(trired == indi[0]),numpar)
        firedge = firedge[0] #get number of TED
        # share 2nd corners is in following patches:
        secedge = np.mod(np.where(trired == indi[1]),numpar)
        secedge = secedge[0]
        # share 3rd corners is in following patches: 
        thiedge = np.mod(np.where(trired == indi[2]),numpar)
        thiedge = thiedge[0]
        # find the triangle sharing 1st and 2nd corners
        tri12 = []
        #pdb.set_trace()
        for j in range(0,firedge.size):
            if np.where(secedge == firedge[j])[0].size > 0:
                pos = np.where(secedge == firedge[j])[0][0]
                shr1 = secedge[pos]
                if shr1 != i:
                    tri12.append(shr1)
        #find the triangle sharing 2nd and 3rd corners
        tri23 = []
        for j in range(0,secedge.size):
            if np.where(thiedge == secedge[j])[0].size > 0:
                pos = np.where(thiedge == secedge[j])[0][0]
                shr1 = thiedge[pos]
                if shr1 != i:
                    tri23.append(shr1)
        #find the triangle sharing 3rd and 1nd corners
        tri31 = []
        for j in range(0,thiedge.size):
            if np.where(firedge == thiedge[j])[0].size > 0:
                pos = np.where(firedge == thiedge[j])[0][0]
                shr1 = firedge[pos]
                if shr1 != i:
                    tri31.append(shr1)
        tris = tri12 + tri23 + tri31
        #print(i)
        #pdb.set_trace()
        
        if len(tris) == 4:
            #center of 1st triangle
            indvert = trired[tris[0],:].astype(int)
            x = np.zeros(3)
            y = np.zeros(3)
            z = np.zeros(3)

            x[0] = p[indvert[0],0]
            x[1] = p[indvert[1],0]
            x[2] = p[indvert[2],0]

            y[0] = q[indvert[0],0]
            y[1] = q[indvert[1],0]
            y[2] = q[indvert[2],0]

            z[0] = r[indvert[0],0]
            z[1] = r[indvert[1],0]
            z[2] = r[indvert[2],0]

            centr_fir = np.zeros(3)
            centr_fir[0] = np.mean(x)
            centr_fir[1] = np.mean(y)
            centr_fir[2] = np.mean(z)

            distri1 = np.sqrt((centr_fir[0]-centr_i[0])**2+(centr_fir[1]-centr_i[1])**2+(centr_fir[2]-centr_i[2])**2)
            #center of 2nd triangle
            indvert = trired[tris[1],:].astype(int)
            x = np.zeros(3)
            y = np.zeros(3)
            z = np.zeros(3)

            x[0] = p[indvert[0],0]
            x[1] = p[indvert[1],0]
            x[2] = p[indvert[2],0]

            y[0] = q[indvert[0],0]
            y[1] = q[indvert[1],0]
            y[2] = q[indvert[2],0]

            z[0] = r[indvert[0],0]
            z[1] = r[indvert[1],0]
            z[2] = r[indvert[2],0]

            centr_sec = np.zeros(3)

            centr_sec[0] = np.mean(x)
            centr_sec[1] = np.mean(y)
            centr_sec[2] = np.mean(z)

            distri2 = np.sqrt((centr_sec[0]-centr_i[0])**2+(centr_sec[1]-centr_i[1])**2+(centr_sec[2]-centr_i[2])**2)

            #% center of 3rd triangle
            indvert = trired[tris[2],:].astype(int)
            x = np.zeros(3)
            y = np.zeros(3)
            z = np.zeros(3)

            x[0] = p[indvert[0],0]
            x[1] = p[indvert[1],0]
            x[2] = p[indvert[2],0]

            y[0] = q[indvert[0],0]
            y[1] = q[indvert[1],0]
            y[2] = q[indvert[2],0]

            z[0] = r[indvert[0],0]
            z[1] = r[indvert[1],0]
            z[2] = r[indvert[2],0]

            centr_thi = np.zeros(3)

            centr_thi[0] = np.mean(x)
            centr_thi[1] = np.mean(y)
            centr_thi[2] = np.mean(z)

            distri3 = np.sqrt((centr_thi[0]-centr_i[0])**2+(centr_thi[1]-centr_i[1])**2+(centr_thi[2]-centr_i[2])**2)

            #% center of 4th triangle
            indvert = trired[tris[3],:].astype(int)
            x = np.zeros(3)
            y = np.zeros(3)
            z = np.zeros(3)

            x[0] = p[indvert[0],0]
            x[1] = p[indvert[1],0]
            x[2] = p[indvert[2],0]

            y[0] = q[indvert[0],0]
            y[1] = q[indvert[1],0]
            y[2] = q[indvert[2],0]

            z[0] = r[indvert[0],0]
            z[1] = r[indvert[1],0]
            z[2] = r[indvert[2],0]

            centr_fou = np.zeros(3)

            centr_fou[0] = np.mean(x)
            centr_fou[1] = np.mean(y)
            centr_fou[2] = np.mean(z)

            distri4 = np.sqrt((centr_fou[0]-centr_i[0])**2+(centr_fou[1]-centr_i[1])**2+(centr_fou[2]-centr_i[2])**2)

            laplac[i,tris[0]] = 1/distri1
            laplac[i,tris[1]] = 1/distri2
            laplac[i,tris[2]] = 1/distri3
            laplac[i,tris[3]] = 1/distri4

            laplac[i,i] = -(1/distri1+ 1/distri2 + 1/distri3 + 1/distri4)

        if len(tris) ==3:
            #center of 1st triangle 
            indvert = trired[tris[0],:].astype(int)
            x = np.zeros(3)
            y = np.zeros(3)
            z = np.zeros(3)

            x[0] = p[indvert[0],0]
            x[1] = p[indvert[1],0]
            x[2] = p[indvert[2],0]

            y[0] = q[indvert[0],0]
            y[1] = q[indvert[1],0]
            y[2] = q[indvert[2],0]

            z[0] = r[indvert[0],0]
            z[1] = r[indvert[1],0]
            z[2] = r[indvert[2],0]

            centr_fir = np.zeros(3)

            centr_fir[0] = np.mean(x)
            centr_fir[1] = np.mean(y)
            centr_fir[2] = np.mean(z)

            distri1 = np.sqrt((centr_fir[0]-centr_i[0])**2+(centr_fir[1]-centr_i[1])**2+(centr_fir[2]-centr_i[2])**2)

            #center of 2nd triangle
            indvert = trired[tris[1],:].astype(int)
            x = np.zeros(3)
            y = np.zeros(3)
            z = np.zeros(3)

            x[0] = p[indvert[0],0]
            x[1] = p[indvert[1],0]
            x[2] = p[indvert[2],0]

            y[0] = q[indvert[0],0]
            y[1] = q[indvert[1],0]
            y[2] = q[indvert[2],0]

            z[0] = r[indvert[0],0]
            z[1] = r[indvert[1],0]
            z[2] = r[indvert[2],0]

            centr_sec = np.zeros(3)

            centr_sec[0] = np.mean(x)
            centr_sec[1] = np.mean(y)
            centr_sec[2] = np.mean(z)

            distri2 = np.sqrt((centr_sec[0]-centr_i[0])**2+(centr_sec[1]-centr_i[1])**2+(centr_sec[2]-centr_i[2])**2)

            #% center of 3rd triangle
            indvert = trired[tris[2],:].astype(int)
            x = np.zeros(3)
            y = np.zeros(3)
            z = np.zeros(3)

            x[0] = p[indvert[0],0]
            x[1] = p[indvert[1],0]
            x[2] = p[indvert[2],0]

            y[0] = q[indvert[0],0]
            y[1] = q[indvert[1],0]
            y[2] = q[indvert[2],0]

            z[0] = r[indvert[0],0]
            z[1] = r[indvert[1],0]
            z[2] = r[indvert[2],0]

            centr_thi = np.zeros(3)

            centr_thi[0] = np.mean(x)
            centr_thi[1] = np.mean(y)
            centr_thi[2] = np.mean(z)

            distri3 = np.sqrt((centr_thi[0]-centr_i[0])**2+(centr_thi[1]-centr_i[1])**2+(centr_thi[2]-centr_i[2])**2)
            
            laplac[i,tris[0]] = 1/distri1
            laplac[i,tris[1]] = 1/distri2
            laplac[i,tris[2]] = 1/distri3

            laplac[i,i] = -(1/distri1+ 1/distri2+ 1/distri3)
        elif len(tris) ==2:
            #center of 1st triangle
            indvert = trired[tris[0],:].astype(int)
            x = np.zeros(3)
            y = np.zeros(3)
            z = np.zeros(3)

            x[0] = p[indvert[0],0]
            x[1] = p[indvert[1],0]
            x[2] = p[indvert[2],0]

            y[0] = q[indvert[0],0]
            y[1] = q[indvert[1],0]
            y[2] = q[indvert[2],0]

            z[0] = r[indvert[0],0]
            z[1] = r[indvert[1],0]
            z[2] = r[indvert[2],0]

            centr_fir = np.zeros(3)
            
            centr_fir[0] = np.mean(x)
            centr_fir[1] = np.mean(y)
            centr_fir[2] = np.mean(z)

            distri1 = np.sqrt((centr_fir[0]-centr_i[0])**2+(centr_fir[1]-centr_i[1])**2+(centr_fir[2]-centr_i[2])**2)

            #center of 2nd triangle
            indvert = trired[tris[1],:].astype(int)
            x = np.zeros(3)
            y = np.zeros(3)
            z = np.zeros(3)

            x[0] = p[indvert[0],0]
            x[1] = p[indvert[1],0]
            x[2] = p[indvert[2],0]

            y[0] = q[indvert[0],0]
            y[1] = q[indvert[1],0]
            y[2] = q[indvert[2],0]

            z[0] = r[indvert[0],0]
            z[1] = r[indvert[1],0]
            z[2] = r[indvert[2],0]

            centr_sec = np.zeros(3)

            centr_sec[0] = np.mean(x)
            centr_sec[1] = np.mean(y)
            centr_sec[2] = np.mean(z)

            distri2 = np.sqrt((centr_sec[0]-centr_i[0])**2+(centr_sec[1]-centr_i[1])**2+(centr_sec[2]-centr_i[2])**2)

            laplac[i,tris[0]] = 1/distri1
            laplac[i,tris[1]] = 1/distri2
            #%laplac(i,tris(3)) = 1/distri3sq ;
            laplac[i,i] = -(1/distri1+1/distri2+1/distri2)

            if top_point ==1:
                #print(top_point)
                #pdb.set_trace()
                laplac[i,i] = -(1/distri1+1/distri2)
            

        elif len(tris) ==1:
            #center of 1st triangle
            indvert = trired[tris[0],:].astype(int)
            x = np.zeros(3)
            y = np.zeros(3)
            z = np.zeros(3)

            x[0] = p[indvert[0],0]
            x[1] = p[indvert[1],0]
            x[2] = p[indvert[2],0]

            y[0] = q[indvert[0],0]
            y[1] = q[indvert[1],0]
            y[2] = q[indvert[2],0]

            z[0] = r[indvert[0],0]
            z[1] = r[indvert[1],0]
            z[2] = r[indvert[2],0]

            centr_fir = np.zeros(3)

            centr_fir[0] = np.mean(x)
            centr_fir[1] = np.mean(y)
            centr_fir[2] = np.mean(z)

            distri1 = np.sqrt((centr_fir[0]-centr_i[0])**2+(centr_fir[1]-centr_i[1])**2+(centr_fir[2]-centr_i[2])**2)

            laplac[i,tris[0]] = 1/distri1
            #%laplac(i,tris(2)) = 1/distri2sq ;
            #%laplac(i,tris(3)) = 1/distri3sq ;
            laplac[i,i] = -(1/distri1+1/distri1+1/distri1)
            if top_point == 1:
                laplac[i,i] = -(1/distri1+1/distri1)
    #pdb.set_trace()
    return laplac



def solve_least_squares(G, d):
    """
    use numpy.linalg.lstsq to solve Gx = d
    
    parameters:
    G: design matrix (m × n)
    d: observation vector (m × 1) or (m,)
    
    return:
    x: parameter vector (n × 1)
    residuals: 
    rank: rank of G
    s: singular value
    """
    import numpy as np
    from scipy.optimize import lsq_linear

    # 确保d是合适的形式
    if len(d.shape) == 2 and d.shape[1] == 1:
        d = d.flatten()
    
    # 求解最小二乘问题
    x, residuals, rank, s = np.linalg.lstsq(G, d, rcond=None)
    # res = lsq_linear(G, d, method='trf')  # 无约束时 bounds 默认为 (-inf, inf)
    # x = res.x
    
    return x, residuals, rank, s



def check_parameters(x):
    """Check if parameters are within reasonable ranges"""
    import numpy as np    
    # Check for NaN or Inf values
    if np.any(np.isnan(x)) or np.any(np.isinf(x)):
        # print(f"Invalid parameter values: {x}")
        return True
    return False


def convert_to_utm_with_specified_zone_epi(insar_coord,  epi_easting, epi_northing,zone_num, zone_letter):
    """
    Convert InSARcoord to UTM coordinates using specified UTM zone.
    Coordinates are returned relative to the epicenter, in km.

    Parameters:
    -----------
    insar_coord : numpy.ndarray
        N×3 array where columns are: [longitude, latitude, data]
    epi_easting: float [m]
        east coordinate of the epicenter (from utm.from_latlon)
    epi_northing: float [m]
        north coordinate of the epicenter (from utm.from_latlon)
    zone_num : int
        UTM zone number to use for all points (e.g., 38)
    zone_letter : str
        UTM zone letter to use for all points (e.g., 'N')

    Returns:
    --------
    new_insar_coord : numpy.ndarray
        N×3 array where columns are: [easting, northing, data] in km
        relative to the epicenter
    """
    import utm
    import numpy as np


    # Extract longitude and latitude columns
    longitudes = insar_coord[:, 0]  # First column: longitude
    latitudes = insar_coord[:, 1]   # Second column: latitude

    # Initialize arrays for UTM coordinates
    n_points = len(insar_coord)
    eastings = np.zeros(n_points)
    northings = np.zeros(n_points)

    # Convert all points using the specified UTM zone
    for i in range(n_points):
        eastings[i], northings[i], _, _ = utm.from_latlon(
            latitudes[i],          # Latitude
            longitudes[i],         # Longitude
            force_zone_number=zone_num,    # Force specific zone number
            force_zone_letter=zone_letter  # Force specific zone letter
        )

    # Create new array with UTM coordinates and original third column
    new_insar_coord = np.column_stack([(eastings - epi_easting)/1000, (northings - epi_northing)/1000, insar_coord[:, 2]])

    return new_insar_coord

def convert_to_utm_with_specified_zone(insar_coord, zone_num, zone_letter):
    """
    Convert InSARcoord to UTM coordinates using specified UTM zone.
    
    Parameters:
    -----------
    insar_coord : numpy.ndarray
        N×3 array where columns are: [longitude, latitude, data]
    zone_num : int
        UTM zone number to use for all points (e.g., 38)
    zone_letter : str
        UTM zone letter to use for all points (e.g., 'N')
    
    Returns:
    --------
    new_insar_coord : numpy.ndarray
        N×3 array where columns are: [easting, northing, data]
    """
    import utm
    import numpy as np


    # Extract longitude and latitude columns
    longitudes = insar_coord[:, 0]  # First column: longitude
    latitudes = insar_coord[:, 1]   # Second column: latitude
    
    # Initialize arrays for UTM coordinates
    n_points = len(insar_coord)
    eastings = np.zeros(n_points)
    northings = np.zeros(n_points)
    
    # Convert all points using the specified UTM zone
    for i in range(n_points):
        eastings[i], northings[i], _, _ = utm.from_latlon(
            latitudes[i],          # Latitude
            longitudes[i],         # Longitude
            force_zone_number=zone_num,    # Force specific zone number
            force_zone_letter=zone_letter  # Force specific zone letter
        )
    
    # Create new array with UTM coordinates and original third column
    new_insar_coord = np.column_stack([eastings/1000, northings/1000, insar_coord[:, 2]])
    
    return new_insar_coord

def slipprior_laplac(trired,p,q,r):
    import pdb
    import  numpy as np
    from numpy import mat
    #% this function calculates the prior propability of the present state of
    #% slip model using the laplacian.
    
    #slipall = slipall.flatten()

    #get the laplacian
    #pdb.set_trace()
    L = laplacian(trired,p,q,r)
    #because we have two types of components,we  need a L*2  matrix
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))
    #laplac = L

    #we convert array to matrix to enhance efficence for matrix computing
    laplac_mat = mat(laplac)

    #ltl = (laplac.T).dot(laplac)
    ltl =  (laplac_mat.T)*laplac_mat
    
    #finallt, convert matrix to array
    return laplac_mat.A,ltl.A

def slipprior(trired,p,q,r,slip):
    import pdb
    import  numpy as np
    from numpy import mat
    #% this function calculates the prior propability of the present state of
    #% slip model using the laplacian.
    slipvec = slip.reshape(slip.size,1)
    #slipall = slipall.flatten()

    #get the laplacian
    #pdb.set_trace()
    L = laplacian(trired,p,q,r)
    #because we have two types of components,we  need a L*2  matrix
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))
    #laplac = L

    #we convert array to matrix to enhance efficence for matrix computing
    laplac_mat = mat(laplac)
    slipvec_mat = mat(slipvec)
    #lapslip = laplac.dot(slipvec)
    #ltl = (laplac.T).dot(laplac)
    ltl =  (laplac_mat.T)*laplac_mat
    #pdb.set_trace()
    #tmp = (slipvec.T).dot(ltl)
    prior =  (slipvec_mat.T)*ltl*slipvec_mat
    #prior = tmp.dot(slipvec)

    #finallt, convert matrix to array
    return prior.A,ltl.A




def save_vector_to_file(vector, filepath, header=None):
    import numpy as np
    """
    save vector to a file
    
    parameter list:
    vector -- numpy type
    filepath -- full path
    header -- optional
    """
    # make sure vector is numpy type
    vector = np.asarray(vector)
    
    # keep  dimension as 1
    vector_flat = vector.flatten()
    
    # open file and write
    with open(filepath, 'w') as f:
        # write title
        if header:
            f.write(f"# {header}\n")
            # f.write(f"# vector length: {len(vector_flat)}\n")
        
        # write elements, one element each column
        for value in vector_flat:
            f.write(f"{value}\n")





def compute_new_fault_center(
    strike_deg: float,
    dip_deg: float,
    x_km: float,
    y_km: float,
    z_km: float,
    delta_u_km: float,
    delta_v_km: float,
) -> tuple:
    """
    Return the (x, y, z) coordinates of a new fault-plane center that lies
    on the same plane as the original fault.

    Parameters
    ----------
    strike_deg : float
        Strike angle in degrees, measured clockwise from North [0, 360).
    dip_deg : float
        Dip angle in degrees, measured downward from horizontal [0, 90].
    x_km, y_km, z_km : float
        Original fault-plane center (km).  z_km is positive downward.
    delta_u_km : float
        Offset along the strike direction (km).
    delta_v_km : float
        Offset along the dip direction (km).  Positive → deeper.

    Returns
    -------
    (x_new, y_new, z_new) : tuple of float
        New fault-plane center (km).
    """
    import math
    

    a = math.radians(strike_deg)
    d = math.radians(dip_deg)

    sin_a, cos_a = math.sin(a), math.cos(a)
    cos_d = math.cos(d)
    sin_d = math.sin(d)

    # P_new = P_orig + Δu * ŝ + Δv * d̂
    #   ŝ = (sin α,  cos α,  0)                              … strike vector (horizontal)
    #   d̂ = (cos α·cos δ,  -sin α·cos δ,  +sin δ)           … dip vector (downward positive)

    x_new = x_km + delta_u_km * sin_a + delta_v_km * cos_a * cos_d
    y_new = y_km + delta_u_km * cos_a - delta_v_km * sin_a * cos_d
    z_new = z_km + delta_v_km * sin_d

    return x_new, y_new, z_new


def posterior_single_rhombus_source_i(model, home, data_use, data_cov, Mw_prior, green_flag, green_store, store_id, nu, velo_file, zone_num, zone_letter):
    '''
    This designs a posterior function for source parameters of a single rhombus source,
    decomposed into two triangular patches (ACD and ABC).

    Different from posterior_single_rhombus_source: model[0] and model[1] are the
    longitude and latitude (degree) of the fault center, and all data point
    positions are given in longitude/latitude (degree). They are converted to
    UTM coordinates (km) with the zone determined from the mean coordinate of
    all data points before Green's functions are calculated.

    The rhombus fault plane is symmetric about its two diagonals AC and BD, which are
    perpendicular to each other, intersect at point K and bisect each other
    (KA = KC, KB = KD).
    - Diagonal AC lies on the fault plane and forms an angle theta with the strike
      direction; theta is measured counter-clockwise from the strike direction to the
      AC direction as viewed from the hanging wall toward the footwall
      (0 deg = AC along strike, 90 deg = AC perpendicular to strike and along up-dip,
      180 deg = AC opposite to strike, negative theta = clockwise rotation).
      Its length is length_ac = length_bd + delta_l with delta_l >= 0 (AC >= BD).
    - Diagonal BD is perpendicular to AC on the fault plane, with length length_bd
      (B is down-dip and D is up-dip when theta = 0).

    IN:
        model: source parameters of a rhombus source
               model[0]  = lon_east      (degree)
               model[1]  = lat_north     (degree)
               model[2]  = centri_depth  (km)
               model[3]  = strike        (degree)
               model[4]  = dip           (degree)
               model[5]  = length_bd     (km), length of diagonal BD
               model[6]  = delta_l       (km), non-negative increment,
                             length of AC = length_bd + delta_l
               model[7]  = theta         (degree), angle from strike direction
                             to AC direction on the fault plane
               model[8]  = rake          (degree)
               model[9]  = slip          (m)
               model[10:] = sigma parameters for each dataset
        home: Home directory
        data_use: filenames of datasets
        Mw_prior: a moment magnitude prior
        green_flag: decide which way to calculate Green's function
        green_store: where the Green's function is stored
        nu: Poisson's ratio
        velo_file: the velocity structure file
        zone_num: UTM zone number used to convert lon/lat into UTM (km)
        zone_letter: UTM zone letter used to convert lon/lat into UTM (km)
    OUT:
        a value of the posterior function for source parameters given observations
    '''
    from math import radians
    import math
    import numpy as np
    import utm
    import pdb

    from foward_model import grn_fun_InSAR_tri_cutde
    from foward_model import grn_fun_InSAR_tri_store
    from foward_model import grn_fun_GNSS_tri_cutde
    from foward_model import grn_fun_GNSS_tri_store
    from foward_model import grn_fun_level_tri_cutde
    from foward_model import grn_fun_level_tri_store

    from geometry import makemesh_rhombus_source

    # get source parameters of a rhombus fault plane
    lon_east     = model[0]
    lat_north    = model[1]
    # convert the fault center from lon/lat to UTM and keep the unit as km
    x_east, y_north, _, _ = utm.from_latlon(lat_north, lon_east,
                                            force_zone_number=zone_num,
                                            force_zone_letter=zone_letter)
    x_east       = x_east/1000
    y_north      = y_north/1000
    centri_depth = model[2]
    strike       = model[3]
    dip          = model[4]
    length_bd    = model[5]
    delta_l      = model[6]
    theta        = model[7]
    rake         = model[8]   # unit is degree
    slip         = model[9]
    slip         = slip.reshape(1, 1)  # 1D to 2D array

    if velo_file is None:
        velo_file_ = velo_file
    else:
        velo_file_ = home + '/' + velo_file

    # Global parameters
    log_posterior_value = 0
    sigma_index = 10  # sigma parameters begin from index 10

    # first, we need check if the fault geometry is reasonable
    # diagonal BD must be positive, and AC must be longer than or equal to BD
    if length_bd <= 0 or delta_l < 0:
        log_posterior_value = -9e15
        return log_posterior_value  # this geometry is not reasonable, return this value and end function

    # the topmost vertex must not be above the Earth's surface;
    # A and C deviate from K in depth by 0.5*length_ac*|sin(theta)|*sin(dip),
    # B and D deviate from K in depth by 0.5*length_bd*|cos(theta)|*sin(dip)
    length_ac = length_bd + delta_l
    dh = 0.5*np.sin(radians(dip))*max(length_ac*np.abs(np.sin(radians(theta))),
                                      length_bd*np.abs(np.cos(radians(theta))))
    if dh > centri_depth:
        log_posterior_value = -9e15
        return log_posterior_value  # this geometry is not reasonable, return this value and end function

    else:  # otherwise, we can model the fault geometry
        p, q, r, trired, xfau, yfau, zfau = makemesh_rhombus_source(
            x_east, y_north, centri_depth, strike, dip, length_bd, delta_l, theta
        )
        numpar = trired.shape[0]  # number of triangular patches (2)

        # reject degenerate rhombus: both triangles (ACD and ABC) share the
        # same area, 0.25*length_ac*length_bd, which must not be too small,
        # otherwise Green's function becomes NaN and crashes the SVD
        area_tri = 0.25 * length_ac * length_bd
        if area_tri < 1e-6:
            log_posterior_value = -9e15
            return log_posterior_value  # degenerate triangle, reject

        # after modeling fault geometry, we can calculate the moment magnitude
        # if the moment magnitude is much deviated from the prior Mw,
        # we don't need to further calculate green functions
        # expand slip to match number of triangular patches for moment calculation
        slip_expanded = np.tile(slip, (numpar, 1))
        momentmag = calc_moment(trired, p, q, r, slip_expanded, velo_file_)

        if momentmag < Mw_prior - 1 or momentmag > Mw_prior + 1:
            log_posterior_value = -9e15
            return log_posterior_value  # this magnitude is not reasonable

        else:  # otherwise, we can calculate data likelihood values
            data = data_use

            if data[0] is not None:  # yes, we have insar data
                num_dataset = len(data[0])  # how many insar datasets we have
                for i in range(num_dataset):
                    data_path = home + '/' + str(data[0][i])

                    InSARdata  = get_InSAR_LOS_data(data_path)
                    # data point positions are given in lon/lat (degree),
                    # convert them to UTM (km)
                    InSARcoord = convert_to_utm_with_specified_zone(InSARdata[:, 0:3], zone_num, zone_letter)
                    InSARvec   = InSARdata[:, 3:6]
                    InSARlos   = InSARdata[:, 6]

                    numdata    = InSARdata.shape[0]

                    sigma      = 10**model[sigma_index]
                    sigma_index = sigma_index + 1  # once loops a dataset, increase the index

                    # if the data covariance matrix is available
                    if data_cov[0] is not None:
                        cov_path = home + '/' + str(data_cov[0][i])
                        insar_cov = np.load(cov_path)
                    else:
                        W = np.ones(numdata)
                        insar_cov = np.diag(W)

                    # calculate data likelihood using triangular Green's functions
                    if green_flag == 1:
                        grn, datavec = grn_fun_InSAR_tri_cutde(InSARcoord, InSARvec, InSARlos, trired, p, q, r, rake, 0.25)
                    if green_flag == 2:
                        grn, datavec = grn_fun_InSAR_tri_store(InSARcoord, InSARvec, InSARlos, trired, p, q, r, rake, green_store, store_id, velo_file_)

                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    # triangular Green's: 2*numpar columns
                    # columns 0:numpar are rake-parallel (one per triangle)
                    # columns numpar: are rake-perpendicular
                    grn_ = grn[:, 0:numpar]  # (n_data, numpar)

                    # all triangles share the same slip and rake (slip_expanded defined above)

                    objfnllikeli, resdata = likelinew(slip_expanded, grn_, datavec, insar_cov)

                    # obtain log of posterior
                    log_value = -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

            if data[1] is not None:  # yes, we have gnss data
                num_dataset = len(data[1])
                for i in range(num_dataset):
                    data_path = home + '/' + str(data[1][i])

                    GNSScoord, GNSSdisp = get_static_GNSS_disp(data_path)
                    # data point positions are given in lon/lat (degree),
                    # convert them to UTM (km)
                    GNSScoord = convert_to_utm_with_specified_zone(GNSScoord, zone_num, zone_letter)
                    numdata    = GNSSdisp.size

                    sigma      = 10**model[sigma_index]
                    sigma_index = sigma_index + 1  # once loops a dataset, increase the index

                    # if the data covariance matrix is available
                    if data_cov[1] is not None:
                        cov_path = home + '/' + str(data_cov[1][i])
                        gnss_cov = np.load(cov_path)
                    else:
                        W = np.ones(numdata)
                        gnss_cov = np.diag(W)

                    # calculate data likelihood using triangular Green's functions
                    if green_flag == 1:
                        grn, datavec = grn_fun_GNSS_tri_cutde(GNSScoord, GNSSdisp, trired, p, q, r, rake, nu)
                    if green_flag == 2:
                        grn, datavec = grn_fun_GNSS_tri_store(GNSScoord, GNSSdisp, trired, p, q, r, rake, green_store, store_id, velo_file_)

                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    # triangular Green's: 2*numpar columns, first numpar = rake-parallel
                    grn_ = grn[:, 0:numpar]  # (n_data, numpar)

                    # all triangles share the same slip and rake (slip_expanded defined above)

                    objfnllikeli, resdata = likelinew(slip_expanded, grn_, datavec, gnss_cov)

                    # obtain log of posterior
                    log_value = -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

            if data[2] is not None:  # yes, we have levelling data
                num_dataset = len(data[2])
                for i in range(num_dataset):
                    data_path = home + '/' + str(data[2][i])

                    Levelcoord, Leveldisp = get_static_level(data_path)
                    # data point positions are given in lon/lat (degree),
                    # convert them to UTM (km)
                    Levelcoord = convert_to_utm_with_specified_zone(Levelcoord, zone_num, zone_letter)
                    numdata     = Leveldisp.size

                    sigma       = model[sigma_index]
                    sigma_index = sigma_index + 1  # once loops a dataset, increase the index

                    # if the data covariance matrix is available
                    if data_cov[2] is not None:
                        cov_path = home + '/' + str(data_cov[2][i])
                        level_cov = np.load(cov_path)
                    else:
                        W = np.ones(numdata)
                        level_cov = np.diag(W)

                    # calculate data likelihood using triangular Green's functions
                    if green_flag == 1:
                        grn, datavec = grn_fun_level_tri_cutde(Levelcoord, Leveldisp, trired, p, q, r, rake, nu)
                    if green_flag == 2:
                        grn, datavec = grn_fun_level_tri_store(Levelcoord, Leveldisp, trired, p, q, r, rake, green_store, store_id, velo_file_)

                    # if NaN exists
                    index = np.where(np.isnan(grn))
                    grn[index] = 0

                    # triangular Green's: 2*numpar columns, first numpar = rake-parallel
                    grn_ = grn[:, 0:numpar]  # (n_data, numpar)

                    # all triangles share the same slip and rake (slip_expanded defined above)

                    objfnllikeli, resdata = likelinew(slip_expanded, grn_, datavec, level_cov)

                    # obtain log of posterior
                    log_value = -numdata/2*np.log10(sigma) - (1/(2*sigma))*objfnllikeli*(np.log10(math.exp(1)))
                    log_posterior_value = log_posterior_value + log_value

    pdf = np.float64(log_posterior_value)
    return pdf
