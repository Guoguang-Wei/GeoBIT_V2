#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Created on Wen Aug 25 2021

@author: wei

functions included:

makemesh
posterior
lin_inv
plot_3D_slip
"""



def makemesh(maxdep,model,surftrace,disct_x,disct_z):
    
    #this function is mainly translated from makemesh.m,Dutta et al.(2021)
    #some parts are added by wei, Fri 29 Oct,2021
    #make discrete patchs disct_x*disct_z
    #this function is suitable when surface trace is a straight line
    
    #input parameters
    #model:    [D1 D2 maxdep S1 S2]
    #surtrace: N*3 coordinates for surface traces
    #disct_x:  numbers of patchs along strike 
    #disct_z:  numbers of patchs along dip

    #return parameters:  
    #p,q,r,trired,ang,xfault,yfault,zfault



    import numpy as np
    from scipy import integrate
    from scipy.optimize import least_squares as lsq
    import math
    import pdb
    import time
    
    a = model[0]/100
    b = model[1]/100
    
    amod1 = model[2]#point solution
    amod2= model[3]/10#scale?

    maxdep = maxdep
    #if amod1 < 2 and amod1 > 0:
    #    amod2 = 4.5*amod2
    xsurf = surftrace[:,0]
    ysurf = surftrace[:,1]
    zsurf = surftrace[:,2]
    
    xdata = np.linspace(xsurf[0],xsurf[-1],disct_x+1)
    ydata = np.linspace(ysurf[0],ysurf[-1],disct_x+1)
    strike = 90 - np.arctan((ydata[1]-ydata[0])/(xdata[1]-xdata[0]))*180/math.pi# average strike?
    #strike = strike*180/math.pi #rad to degree
    
    # to save rectangle vertex
    xfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    yfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    zfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    

    # added by wei,Fri 29 Oct 2021
    # this part is to fix bug when a == 0
    if a==0:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c   = xi1 - b*zi1
            pol = np.poly1d([b,c])
            pol_diff = np.polyder(pol,1)
            integrad =  np.sqrt((pol_diff[0])**2+1)
            fulllen = integrad*zi2 - integrad*zi1
            length = lambda z:integrad*z
            
            seglen = abs(fulllen/disct_z)
            
            zinc = np.zeros(disct_z+1)
            zinc[0] = zi1
            for kl in range(0,disct_z):
                if kl == 0:
                    func = integrad*zi1-seglen
                else:
                    func = length(zinc[kl])-seglen
                F = lambda z:length(z)-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
    else:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c = xi1 - a*zi1**2 - b*zi1
            xi2 = a*zi2**2 + b*zi2 + c
            pol = np.poly1d([a,b,c])
            #pdb.set_trace()
            pol_diff = np.polyder(pol,1)
            integrad = lambda z: np.sqrt((pol_diff[1]*z+pol_diff[0])**2+1)
            fulllen = integrate.quad(integrad,zi1,zi2)
            fulllen = fulllen[0]
            length = lambda z: integrate.quad(integrad,0,z)

            seglen = abs(fulllen/disct_z)

            zinc = np.zeros(disct_z+1)
            zinc[0] = zi1
            #pdb.set_trace()
            for kl in range(0,disct_z):
                if kl == 0:
                    func = integrate.quad(integrad,0,zi1)[0] -seglen
                else:
                    func = length(zinc[kl])[0]-seglen
                F = lambda z:length(z)[0]-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
                xinc = a*zinc**2+b*zinc+c
                #print(xinc)
                #pdb.set_trace()
    for i in range(0,disct_x+1):
        x_surf = xdata[i]
        y_surf = ydata[i]
        z_surf = zsurf[0]

        if i == 0:
            pol = np.array([a,b,c])
        else:
            pd = x_surf - xdata[0]
            pol = np.array([a,b,c])
            pol[2]=pol[2]+pd
        xinc = np.polyval(pol,zinc)
        xinc[0] = x_surf
        stri = np.mean(strike)
        dirn = stri + 90
        if dirn > 0 and dirn <= 90:
            dirn = 90 - dirn
        elif dirn > 90 and dirn <= 270:
            dirn = -(dirn - 90)
        elif dirn >270 and dirn <= 360:
            dirn = 180- (dirn- 270)
        yinc = np.zeros(len(xinc))
        yinc[0] = y_surf
        for j in range(1,len(xinc)):
            yinc[j] = np.tan(dirn*math.pi/180)*(xinc[j]-xinc[0]) + yinc[0]
        
        xfault[:,i] = xinc
        yfault[:,i] = yinc
        zfault[:,i] = zinc
    #print(xfault)
    #print(yfault)
    #print(zfault)
    #pdb.set_trace()
    p1 = np.array([xfault[-1, 0], yfault[-1, 0]])
    p2 = np.array([xfault[-1,-1], yfault[-1,-1]])
    
    p1ref = findpoint(p1,p2,p1)# coordinate transform
    p2ref = findpoint(p1,p2,p2)
    
    #print(p1)
    #print(p2)
    #amod1 and amod2 conrol curve
    diffx = np.zeros(disct_x)
    diffy = np.zeros(disct_x)
    botfaultx = np.zeros(disct_x)
    botfaulty = np.zeros(disct_x)
    #pdb.set_trace()
    for i in range(1,disct_x):
        top = np.zeros(2)
        bottom = np.zeros(2)
        top[0] = xfault[0,i]
        top[1] = yfault[0,i]
        bottom[0] = xfault[-1,i]
        bottom[1] = yfault[-1,i]

        topref    = findpoint(p1,p2,top)
        bottomref = findpoint(p1,p2,bottom)
    
        Apol = (topref[1] - bottomref[1])/(topref[0]-bottomref[0])
        Bpol  = topref[1] - Apol*topref[0]
        #print(Apol)
        #along strike is just as a line,our line is perpendicular to the strike  
        if Apol == float('inf') or Bpol == float('inf') or Apol > 1e10 or Bpol > 1e10:
            xfault_newref = topref[0]
            #print('ok')
            yfault_newref = amod2*(xfault_newref)*(xfault_newref-amod1)*(xfault_newref-2)
        else:
            #print(model)
            #pdb.set_trace()
            polsolve = np.zeros(4)
            polsolve[0] = amod2 
            polsolve[1] = -(2+amod1)*amod2
            polsolve[2] = (amod1*amod2*2- Apol) 
            polsolve[3] = -Bpol
            solx = np.roots(polsolve)#only return real number
            #print(solx)
            ind = np.where((solx>0) & (solx< 2) & (solx.imag == 0))
            indreal = ind[0].astype('int') # because index is int
            #print(indreal)
            #if indreal.size > 0:
            #xfault_newref = np.zeros(indreal.size,0)
            xfault_newref = np.full_like(indreal,0).astype('float') #because coord is float
            for k in range(indreal.size):
                xfault_newref[k] = solx[indreal[k]].real
            #if indreal.size >0:
            #    indimag = np.where(imag(solx) ==0)
            #    indimag = indimag[0][0]
            #    xfault_newref = float(solx[indimag].real)
            #print(xfault_newref)
            xfault_newref   = min(xfault_newref)
            yfault_newref   = Apol*xfault_newref + Bpol
        
        xyfault_newref    = np.zeros(2)
        xyfault_newref[0] = xfault_newref 
        xyfault_newref[1] = yfault_newref
        fault_new = reversefindpoint(p1,p2,xyfault_newref)
        xfault_new = fault_new[0].real
        yfault_new = fault_new[1].real

        botfaultx[i] = xfault_new
        botfaulty[i] = yfault_new
        diffx[i] = bottom[0] - xfault_new
        diffy[i] = bottom[1] - yfault_new
    #print(botfaultx)
    #print(botfaulty)
    #print(diffx)
    #print(diffy)

    for i in range(1,disct_x+1):
        if i == disct_x:
            for j in range(1,disct_z+1):
                #pdb.set_trace()
                if j == disct_z:
                    xfault[j,i] = xfault[j,i]- 0.8*diffx[i-1]* (j-1)/(disct_z-1)
                    yfault[j,i] = yfault[j,i]- 0.8*diffy[i-1]* (j-1)/(disct_z-1)
                else:
                    xfault[j,i] = xfault[j,i]- diffx[i-1]* (j-1)/(disct_z-1)
                    yfault[j,i] = yfault[j,i]- diffy[i-1]* (j-1)/(disct_z-1)
        else:
            xfault[-1,i] = botfaultx[i]
            yfault[-1,i] = botfaulty[i]
            for j in range(1,disct_z):
                xfault[j,i] = xfault[j,i]- diffx[i]* (j-1)/(disct_z-1)
                yfault[j,i] = yfault[j,i]- diffy[i]* (j-1)/(disct_z-1)
    #print(xfault)
    #print(yfault)
  
    ang1=np.zeros(disct_z-1)
    j=0
    for i in range(1,disct_z):
        zdiff = abs(np.mean(zfault[i+1,:]) - np.mean(zfault[i,:]))
        xdiff = abs(np.mean(xfault[i+1,:]) - np.mean(xfault[i,:]))
        theta = np.arctan(zdiff/xdiff)*180/math.pi
        diffall = np.sqrt(diffx**2+diffy**2)

        if (theta > 40) or (max(diffall)>50):
            ang1[j] = 0
        else:
            ang1[j] = 1
        j = j + 1
    #print(ang1)
   
    c = np.where(ang1==0)
    
    if np.size(c) >0:
        ang = 0
    else:
        ang = 1

    #print(np.where(ang1==0))
    #print(len(np.where(ang1==0)))
    p = (xfault.T).reshape(-1,1)
    q = (yfault.T).reshape(-1,1)
    r = (zfault.T).reshape(-1,1)
    #pdb.set_trace()

    rowp = xfault.shape[0]
    colp = yfault.shape[1]

    numpatch = 2*((rowp-1)*(colp-1))
    #pdb.set_trace()

    trired = np.zeros(numpatch*3).reshape(numpatch,3)
    k = 0
    #trired = []
    for i in range(0,colp-1):
        for j in range(0,rowp-1):

            trired[k,:]   = np.array([i*rowp+j, i*rowp+j+1, (i+1)*rowp+j+1])
            
            trired[k+1,:] = np.array([i*rowp+j, (i+1)*rowp+j+1, (i+1)*rowp+j])
            
            k = k +2
    #print(trired)
    #print(trired.shape)

    return p,q,r,trired,ang,xfault,yfault,zfault



def findpoint(p1,p2,somep):
    
    # [p] = findpoint(p1,p2,somep) ;
    # this finds somep in the changed refernce CS where p1 p2 on 0 ,2 on xaxi
    import math
    import numpy as np

    x1 = p1[0]
    y1 = p1[1]
    x2 = p2[0]
    y2 = p2[1]
    scale = 2/np.sqrt((x2-x1)**2+(y2-y1)**2)
    angrot_r = np.arctan((y2-y1)/(x2-x1))
    angrot = angrot_r*180/math.pi#rad to degree
    if x1 > x2:
        scale = -scale
    rotA = np.zeros(4).reshape(2,2)
    rotA[0,0] = np.cos(angrot_r)
    rotA[0,1] = np.sin(angrot_r)
    rotA[1,0] = -np.sin(angrot_r)
    rotA[1,1] = np.cos(angrot_r)
       
    trans = scale*rotA.dot(p1.reshape(2,1))

    p = scale*rotA.dot(somep.reshape(2,1)) - trans
    
    return p


def reversefindpoint(p1,p2,somep):

    import numpy as np
    import math

    x1=p1[0]
    y1=p1[1]
    x2=p2[0]
    y2=p2[1]

    scale = 2/np.sqrt((x2-x1)**2+(y2-y1)**2)
    angrot_r = np.arctan((y2-y1)/(x2-x1))
    angrot = angrot_r*180/math.pi#rad to degree

    if x1>x2:
        scale = -scale
    
    rotA = np.zeros(4).reshape(2,2)
    rotA[0,0] = np.cos(angrot_r)
    rotA[0,1] = np.sin(angrot_r)
    rotA[1,0] = -np.sin(angrot_r)
    rotA[1,1] = np.cos(angrot_r)
    trans = scale*rotA.dot(p1.reshape(2,1))
    p = (1/scale)*np.linalg.inv(rotA).dot(somep.reshape(2,1)+trans)

    return p

def makemesh_maduo(maxdep,model,surftrace,disct_z):
    #this function is modified from makemesh_masterfault
    #target for maduo earthquake

    import numpy as np
    from scipy import integrate
    from scipy.optimize import least_squares as lsq
    import math
    import pdb
    import time


    a = model[0]/100
    b = model[1]/100
    amod1 = model[2]
    amod2 = model[3]/10

    xdata = surftrace[:,0]
    ydata = surftrace[:,1]
    zsurf = surftrace[:,2]

    num_x =  xdata.shape[0]
    strike = np.zeros(num_x)
    #strikes for started and ended points are preferentially determined
    strike[0] = 90 - np.arctan((ydata[1]-ydata[0])/(xdata[1]-xdata[0]))*180/math.pi
    strike[num_x-1] = 90 - np.arctan((ydata[num_x-1]-ydata[num_x-2])/(xdata[num_x-1]-xdata[num_x-2]))*180/math.pi
    for i in range(1,num_x-1):
        strike1 = 90 - np.arctan((ydata[i]-ydata[i-1])/(xdata[i]-xdata[i-1]))*180/math.pi
        strike2 = 90 - np.arctan((ydata[i+1]-ydata[i])/(xdata[i+1]-xdata[i]))*180/math.pi
        strike[i] = 0.5*(strike1 + strike2)

    # this part is to fix bug when a == 0


    # this part is to fix bug when a == 0
    if a==0:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c   = xi1 - b*zi1
            pol = np.poly1d([b,c])
            pol_diff = np.polyder(pol,1)
            integrad =  np.sqrt((pol_diff[0])**2+1)
            fulllen = integrad*zi2 - integrad*zi1
            length = lambda z:integrad*z

            seglen = abs(fulllen/disct_z)

            #zinc = np.zeros(disct_z+1)
            zinc = np.zeros(6+1)#need set
            zinc[0] = zi1
            for kl in range(0,6):#need set
                if kl == 0:
                    func = integrad*zi1-seglen
                else:
                    func = length(zinc[kl])-(kl+1)*seglen#need set
                F = lambda z:length(z)-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
    else:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c = xi1 - a*zi1**2 - b*zi1
            xi2 = a*zi2**2 + b*zi2 + c
            pol = np.poly1d([a,b,c])
            #pdb.set_trace()
            pol_diff = np.polyder(pol,1)
            integrad = lambda z: np.sqrt((pol_diff[1]*z+pol_diff[0])**2+1)
            fulllen = integrate.quad(integrad,zi1,zi2)
            fulllen = fulllen[0]
            length = lambda z: integrate.quad(integrad,0,z)

            seglen = abs(fulllen/disct_z)

            #zinc = np.zeros(disct_z+1)
            zinc = np.zeros(6+1)#need set
            zinc[0] = zi1
            #pdb.set_trace()
            for kl in range(0,6):#need set
                if kl == 0:
                    func = integrate.quad(integrad,0,zi1)[0] -seglen
                else:
                    func = length(zinc[kl])[0]-(kl+1)*seglen#need set
                F = lambda z:length(z)[0]-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
                xinc = a*zinc**2+b*zinc+c
                #print(xinc)
                #pdb.set_trace()

    # number of patchs along strike
    disct_x = num_x -1
    # to save rectangle vertex
    xfault = np.zeros((disct_x+1)*(6+1)).reshape(6+1,disct_x+1)#need set
    yfault = np.zeros((disct_x+1)*(6+1)).reshape(6+1,disct_x+1)
    zfault = np.zeros((disct_x+1)*(6+1)).reshape(6+1,disct_x+1)
    for i in range(0,disct_x+1):
        x_surf = xdata[i]
        y_surf = ydata[i]
        if i == 0:
            pol = np.array([a,b,c])
        else:
            pd = x_surf - xdata[0]
            pol = np.array([a,b,c])
            pol[2]=pol[2]+pd
        xinc = np.polyval(pol,zinc)
        xinc[0] = x_surf
        stri = np.mean(strike)
        #direction of the polynomial curve
        dirn = stri + 90
        if dirn > 0 and dirn <= 90:
            dirn = 90 - dirn
        elif dirn > 90 and dirn <= 270:
            dirn = -(dirn - 90)
        elif dirn >270 and dirn <= 360:
            dirn = 180- (dirn- 270)
        yinc = np.zeros(len(xinc))
        yinc[0] = y_surf
        for j in range(1,len(xinc)):
            yinc[j] = np.tan(dirn*math.pi/180)*(xinc[j]-xinc[0]) + yinc[0]
        xfault[:,i] = xinc
        yfault[:,i] = yinc
        zfault[:,i] = zinc
    p1 = np.array([xfault[-1, 0], yfault[-1, 0]])
    p2 = np.array([xfault[-1,-1], yfault[-1,-1]])

    p1ref = findpoint(p1,p2,p1)# coordinate transform
    p2ref = findpoint(p1,p2,p2)

    #------amod1 and amod2 conrol curve------
    diffx = np.zeros(disct_x)
    diffy = np.zeros(disct_x)
    botfaultx = np.zeros(disct_x)
    botfaulty = np.zeros(disct_x)
    #pdb.set_trace()
    for i in range(1,disct_x):
        top = np.zeros(2)
        bottom = np.zeros(2)
        top[0] = xfault[0,i]
        top[1] = yfault[0,i]
        bottom[0] = xfault[-1,i]
        bottom[1] = yfault[-1,i]

        topref    = findpoint(p1,p2,top)
        bottomref = findpoint(p1,p2,bottom)

        Apol = (topref[1] - bottomref[1])/(topref[0]-bottomref[0])
        Bpol  = topref[1] - Apol*topref[0]
        #print(Apol)
        #along strike is just as a line,our line is perpendicular to the strike
        if Apol == float('inf') or Bpol == float('inf') or Apol > 1e10 or Bpol > 1e10:
            xfault_newref = topref[0]
            #print('ok')
            yfault_newref = amod2*(xfault_newref)*(xfault_newref-amod1)*(xfault_newref-2)
        else:
            #print(model)
            #pdb.set_trace()
            polsolve = np.zeros(4)
            polsolve[0] = amod2
            polsolve[1] = -(2+amod1)*amod2
            polsolve[2] = (amod1*amod2*2- Apol)
            polsolve[3] = -Bpol
            solx = np.roots(polsolve)#only return real number
            #print(solx)
            ind = np.where((solx>0) & (solx< 2) & (solx.imag == 0))

            indreal = ind[0].astype('int') # because index is int
            #print(indreal)
            #if indreal.size > 0:
            #xfault_newref = np.zeros(indreal.size,0)
            xfault_newref = np.full_like(indreal,0).astype('float') #because coord is float
            for k in range(indreal.size):
                xfault_newref[k] = solx[indreal[k]].real
            #if indreal.size >0:
            #    indimag = np.where(imag(solx) ==0)
            #    indimag = indimag[0][0]
            #    xfault_newref = float(solx[indimag].real)
            #print(xfault_newref)
            xfault_newref   = min(xfault_newref)
            yfault_newref   = Apol*xfault_newref + Bpol
        xyfault_newref    = np.zeros(2)
        xyfault_newref[0] = xfault_newref
        xyfault_newref[1] = yfault_newref
        fault_new = reversefindpoint(p1,p2,xyfault_newref)
        xfault_new = fault_new[0].real
        yfault_new = fault_new[1].real

        botfaultx[i] = xfault_new
        botfaulty[i] = yfault_new
        diffx[i] = bottom[0] - xfault_new
        diffy[i] = bottom[1] - yfault_new
    #modified,2021/11/05
    #for i in range(1,disct_x+1):
    #for i in range(1,disct_x+1):
    for i in range(1,disct_x):
        if i == disct_x:
            for j in range(1,6+1):#need set
                #pdb.set_trace()
                if j == disct_z:
                    xfault[j,i] = xfault[j,i]- 0.8*diffx[i-1]* (j-1)/(disct_z-1)
                    yfault[j,i] = yfault[j,i]- 0.8*diffy[i-1]* (j-1)/(disct_z-1)
                else:
                    xfault[j,i] = xfault[j,i]- diffx[i-1]* (j-1)/(disct_z-1)
                    yfault[j,i] = yfault[j,i]- diffy[i-1]* (j-1)/(disct_z-1)
        else:
            xfault[-1,i] = botfaultx[i]
            yfault[-1,i] = botfaulty[i]
            for j in range(0,6):
                xfault[j,i] = xfault[j,i]- diffx[i]*j*(j+1)*0.5/(disct_z)#need set
                yfault[j,i] = yfault[j,i]- diffy[i]*j*(j+1)*0.5/(disct_z)#need set

    ang1=np.zeros(disct_z-1)
    j=0
    for i in range(1,6):#need set
        zdiff = abs(np.mean(zfault[i+1,:]) - np.mean(zfault[i,:]))
        xdiff = abs(np.mean(xfault[i+1,:]) - np.mean(xfault[i,:]))
        theta = np.arctan(zdiff/xdiff)*180/math.pi
        diffall = np.sqrt(diffx**2+diffy**2)

        if (theta > 40) or (max(diffall)>50):
            ang1[j] = 0
        else:
            ang1[j] = 1
        j = j + 1
    #print(ang1)

    c = np.where(ang1==0)

    if np.size(c) >0:
        ang = 0
    else:
        ang = 1

    #print(np.where(ang1==0))
    #print(len(np.where(ang1==0)))
    p = (xfault.T).reshape(-1,1)
    q = (yfault.T).reshape(-1,1)
    r = (zfault.T).reshape(-1,1)
    #pdb.set_trace()

    rowp = xfault.shape[0]
    colp = yfault.shape[1]

    numpatch = 2*((rowp-1)*(colp-1))
    #pdb.set_trace()

    trired = np.zeros(numpatch*3).reshape(numpatch,3)
    k = 0
    #trired = []
    for i in range(0,colp-1):
        for j in range(0,rowp-1):

            trired[k,:]   = np.array([i*rowp+j, i*rowp+j+1, (i+1)*rowp+j+1])

            trired[k+1,:] = np.array([i*rowp+j, (i+1)*rowp+j+1, (i+1)*rowp+j])

            k = k +2
    #print(trired)
    #print(trired.shape)

    return p,q,r,trired,ang,xfault,yfault,zfault

def makemesh_rect_source_onlydip(maxdep,model,surftrace,disct_z):
    #this function aims to creat a fault surface of dip variation with depth, using rectangular patch
    # first created, 12 April, 2022
    import numpy as np
    from scipy import integrate
    from scipy.optimize import least_squares as lsq
    import math
    import pdb
    import time
    '''
    maxdep: max depth of fault surface
    model [D1 D2]:two coeffients to control dip-variation
    surftrace: coordinate array for the top edge of the fault
    disct_z: numbers to discrete fault surface in the down-dip direction
    '''

    a = model[0]/100
    b = model[1]/100
    #amod1 = model[2]
    #amod2 = model[3]/10

    xdata = surftrace[:,0]
    ydata = surftrace[:,1]
    zsurf = surftrace[:,2]

    num_x =  xdata.shape[0]
    strike = np.zeros(num_x)
    #strikes for started and ended points are preferentially determined
    strike[0] = 90 - np.arctan((ydata[1]-ydata[0])/(xdata[1]-xdata[0]))*180/math.pi
    strike[num_x-1] = 90 - np.arctan((ydata[num_x-1]-ydata[num_x-2])/(xdata[num_x-1]-xdata[num_x-2]))*180/math.pi
    for i in range(1,num_x-1):
        strike1 = 90 - np.arctan((ydata[i]-ydata[i-1])/(xdata[i]-xdata[i-1]))*180/math.pi
        strike2 = 90 - np.arctan((ydata[i+1]-ydata[i])/(xdata[i+1]-xdata[i]))*180/math.pi
        strike[i] = 0.5*(strike1 + strike2)
    # this part is to fix bug when a == 0
    if a==0:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c   = xi1 - b*zi1
            pol = np.poly1d([b,c])
            pol_diff = np.polyder(pol,1)
            integrad =  np.sqrt((pol_diff[0])**2+1)
            fulllen = integrad*zi2 - integrad*zi1
            length = lambda z:integrad*z

            seglen = abs(fulllen/disct_z)

            zinc = np.zeros(disct_z+1)
            zinc[0] = zi1
            for kl in range(0,disct_z):
                if kl == 0:
                    func = integrad*zi1-seglen
                else:
                    func = length(zinc[kl])-seglen
                F = lambda z:length(z)-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']

    else:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c = xi1 - a*zi1**2 - b*zi1
            xi2 = a*zi2**2 + b*zi2 + c
            pol = np.poly1d([a,b,c])
            #pdb.set_trace()
            pol_diff = np.polyder(pol,1)
            integrad = lambda z: np.sqrt((pol_diff[1]*z+pol_diff[0])**2+1)
            fulllen = integrate.quad(integrad,zi1,zi2)
            fulllen = fulllen[0]
            length = lambda z: integrate.quad(integrad,0,z)

            seglen = abs(fulllen/disct_z)

            zinc = np.zeros(disct_z+1)
            zinc[0] = zi1
            #pdb.set_trace()
            for kl in range(0,disct_z):
                if kl == 0:
                    func = integrate.quad(integrad,0,zi1)[0] -seglen
                else:
                    func = length(zinc[kl])[0]-seglen
                F = lambda z:length(z)[0]-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
                xinc = a*zinc**2+b*zinc+c
                #print(xinc)
                #pdb.set_trace()
    # number of patchs along strike 
    disct_x = num_x -1
    # to save rectangle vertex
    xfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    yfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    zfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    for i in range(0,disct_x+1):
        x_surf = xdata[i]
        y_surf = ydata[i]
        if i == 0:
            pol = np.array([a,b,c])
        else:
            pd = x_surf - xdata[0]
            pol = np.array([a,b,c])
            pol[2]=pol[2]+pd
        xinc = np.polyval(pol,zinc)
        xinc[0] = x_surf
        stri = np.mean(strike)
        #direction of the polynomial curve
        dirn = stri + 90
        if dirn > 0 and dirn <= 90:
            dirn = 90 - dirn
        elif dirn > 90 and dirn <= 270:
            dirn = -(dirn - 90)
        elif dirn >270 and dirn <= 360:
            dirn = 180- (dirn- 270)
        yinc = np.zeros(len(xinc))
        yinc[0] = y_surf
        for j in range(1,len(xinc)):
            yinc[j] = np.tan(dirn*math.pi/180)*(xinc[j]-xinc[0]) + yinc[0]
        xfault[:,i] = xinc
        yfault[:,i] = yinc
        zfault[:,i] = zinc
    ang = 0
    #print(np.where(ang1==0))
    #print(len(np.where(ang1==0)))
    p = (xfault.T).reshape(-1,1)
    q = (yfault.T).reshape(-1,1)
    r = (zfault.T).reshape(-1,1)
    #pdb.set_trace()

    rowp = xfault.shape[0]
    colp = yfault.shape[1]

    numpatch = (rowp-1)*(colp-1)
    #pdb.set_trace()

    trired = np.zeros(numpatch*4).reshape(numpatch,4)
    k = 0
    #trired = []
    for i in range(0,colp-1):
        for j in range(0,rowp-1):

            trired[k,:] = np.array([i*rowp+j, i*rowp+j+1,(i+1)*rowp+j+1,(i+1)*rowp+j]) 
            k = k + 1
    #print(trired)
    #print(trired.shape)

    return p,q,r,trired,ang,xfault,yfault,zfault



def makemesh_maduo_onlydip(maxdep,model,surftrace,disct_z):
    #this function is modified from makemesh_masterfault
    #target for maduo earthquake

    import numpy as np
    from scipy import integrate
    from scipy.optimize import least_squares as lsq
    import math
    import pdb
    import time


    a = model[0]/100
    b = model[1]/100
    #amod1 = model[2]
    #amod2 = model[3]/10

    xdata = surftrace[:,0]
    ydata = surftrace[:,1]
    zsurf = surftrace[:,2]

    num_x =  xdata.shape[0]
    strike = np.zeros(num_x)
    #strikes for started and ended points are preferentially determined
    strike[0] = 90 - np.arctan((ydata[1]-ydata[0])/(xdata[1]-xdata[0]))*180/math.pi
    strike[num_x-1] = 90 - np.arctan((ydata[num_x-1]-ydata[num_x-2])/(xdata[num_x-1]-xdata[num_x-2]))*180/math.pi
    for i in range(1,num_x-1):
        strike1 = 90 - np.arctan((ydata[i]-ydata[i-1])/(xdata[i]-xdata[i-1]))*180/math.pi
        strike2 = 90 - np.arctan((ydata[i+1]-ydata[i])/(xdata[i+1]-xdata[i]))*180/math.pi
        strike[i] = 0.5*(strike1 + strike2)

    # this part is to fix bug when a == 0
    if a==0:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c   = xi1 - b*zi1
            pol = np.poly1d([b,c])
            pol_diff = np.polyder(pol,1)
            integrad =  np.sqrt((pol_diff[0])**2+1)
            fulllen = integrad*zi2 - integrad*zi1
            length = lambda z:integrad*z

            seglen = abs(fulllen/disct_z)

            #zinc = np.zeros(disct_z+1)
            zinc = np.zeros(6+1)#need set
            zinc[0] = zi1
            for kl in range(0,6):#need set
                if kl == 0:
                    func = integrad*zi1-seglen
                else:
                    func = length(zinc[kl])-(kl+1)*seglen#need set
                F = lambda z:length(z)-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
    else:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c = xi1 - a*zi1**2 - b*zi1
            xi2 = a*zi2**2 + b*zi2 + c
            pol = np.poly1d([a,b,c])
            #pdb.set_trace()
            pol_diff = np.polyder(pol,1)
            integrad = lambda z: np.sqrt((pol_diff[1]*z+pol_diff[0])**2+1)
            fulllen = integrate.quad(integrad,zi1,zi2)
            fulllen = fulllen[0]
            length = lambda z: integrate.quad(integrad,0,z)

            seglen = abs(fulllen/disct_z)

            #zinc = np.zeros(disct_z+1)
            zinc = np.zeros(6+1)#need set
            zinc[0] = zi1
            #pdb.set_trace()
            for kl in range(0,6):#need set
                if kl == 0:
                    func = integrate.quad(integrad,0,zi1)[0] -seglen
                else:
                    func = length(zinc[kl])[0]-(kl+1)*seglen#need set
                F = lambda z:length(z)[0]-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
                xinc = a*zinc**2+b*zinc+c
                #print(xinc)
                #pdb.set_trace()

    # number of patchs along strike
    disct_x = num_x -1
    # to save rectangle vertex
    xfault = np.zeros((disct_x+1)*(6+1)).reshape(6+1,disct_x+1)#need set
    yfault = np.zeros((disct_x+1)*(6+1)).reshape(6+1,disct_x+1)
    zfault = np.zeros((disct_x+1)*(6+1)).reshape(6+1,disct_x+1)
    for i in range(0,disct_x+1):
        x_surf = xdata[i]
        y_surf = ydata[i]
        if i == 0:
            pol = np.array([a,b,c])
        else:
            pd = x_surf - xdata[0]
            pol = np.array([a,b,c])
            pol[2]=pol[2]+pd
        xinc = np.polyval(pol,zinc)
        xinc[0] = x_surf
        stri = np.mean(strike)
        #direction of the polynomial curve
        dirn = stri + 90
        if dirn > 0 and dirn <= 90:
            dirn = 90 - dirn
        elif dirn > 90 and dirn <= 270:
            dirn = -(dirn - 90)
        elif dirn >270 and dirn <= 360:
            dirn = 180- (dirn- 270)
        yinc = np.zeros(len(xinc))
        yinc[0] = y_surf
        for j in range(1,len(xinc)):
            yinc[j] = np.tan(dirn*math.pi/180)*(xinc[j]-xinc[0]) + yinc[0]
        xfault[:,i] = xinc
        yfault[:,i] = yinc
        zfault[:,i] = zinc


    ang1=np.zeros(6-1)#need set
    j=0
    '''
    for i in range(1,6):#need set
        zdiff = abs(np.mean(zfault[i+1,:]) - np.mean(zfault[i,:]))
        xdiff = abs(np.mean(xfault[i+1,:]) - np.mean(xfault[i,:]))
        theta = np.arctan(zdiff/xdiff)*180/math.pi
        diffall = np.sqrt(0**2+0**2)

        if (theta > 40) or (max(diffall)>50):
            ang1[j] = 0
        else:
            ang1[j] = 1
        j = j + 1
    #print(ang1)

    c = np.where(ang1==0)

    if np.size(c) >0:
        ang = 0
    else:
        ang = 1
    '''
    ang = 0
    #print(np.where(ang1==0))
    #print(len(np.where(ang1==0)))
    p = (xfault.T).reshape(-1,1)
    q = (yfault.T).reshape(-1,1)
    r = (zfault.T).reshape(-1,1)
    #pdb.set_trace()

    rowp = xfault.shape[0]
    colp = yfault.shape[1]

    numpatch = 2*((rowp-1)*(colp-1))
    #pdb.set_trace()

    trired = np.zeros(numpatch*3).reshape(numpatch,3)
    k = 0
    #trired = []
    for i in range(0,colp-1):
        for j in range(0,rowp-1):

            trired[k,:]   = np.array([i*rowp+j, i*rowp+j+1, (i+1)*rowp+j+1])

            trired[k+1,:] = np.array([i*rowp+j, (i+1)*rowp+j+1, (i+1)*rowp+j])

            k = k +2
    #print(trired)
    #print(trired.shape)

    return p,q,r,trired,ang,xfault,yfault,zfault


def makemesh_rectangular_source_multi_segment(segment_xyz,dip_of_each_segment,width_of_segment):
    '''
    this function aims to create multi rectangular source based on segmentation of surface rupture traces
    '''
    from math import pi   
    import numpy as np
    import pdb
    #the number of segments
    numseg = len(segment_xyz)
    #crate a matrix to save coordinate for all corners of rectangular source
    #four corners for each rectangular source
    xfault = np.zeros((2,2*numseg))
    yfault = np.zeros((2,2*numseg))
    zfault = np.zeros((2,2*numseg))

    for i in range(0,numseg):
        surf_xyz = segment_xyz[i]
        # 1...4 
        # .   .
        # 2...3
        x1 = surf_xyz[0,0]
        y1 = surf_xyz[0,1]
        z1 = surf_xyz[0,2]

        x4 = surf_xyz[1,0]
        y4 = surf_xyz[1,1]
        z4 = surf_xyz[1,2]

        #calculate strike
        strike = 90 - np.arctan((y4 - y1)/(x4 - x1))*180/pi
        dip = dip_of_each_segment[i]
        width = width_of_segment[i]

        x2 = x1 + width*np.cos(dip*pi/180)*np.cos(strike*pi/180)
        y2 = y1 - width*np.cos(dip*pi/180)*np.sin(strike*pi/180)
        z2 = z1 - width*np.sin(dip*pi/180)

        x3 = x4 + width*np.cos(dip*pi/180)*np.cos(strike*pi/180)
        y3 = y4 - width*np.cos(dip*pi/180)*np.sin(strike*pi/180)
        z3 = z4 - width*np.sin(dip*pi/180)

        xfault[0,2*i]   = x1
        xfault[0,2*i+1] = x4
        xfault[1,2*i]   = x2
        xfault[1,2*i+1] = x3

        yfault[0,2*i] = y1
        yfault[0,2*i+1] = y4
        yfault[1,2*i] = y2
        yfault[1,2*i+1] = y3

        zfault[0,2*i] = z1
        zfault[0,2*i+1] = z4
        zfault[1,2*i] = z2
        zfault[1,2*i+1] = z3

    p = (xfault.T).reshape(-1,1)
    q = (yfault.T).reshape(-1,1)
    r = (zfault.T).reshape(-1,1)
    #pdb.set_trace()

    rowp = xfault.shape[0]
    colp = xfault.shape[1]

    numpatch = numseg
    #pdb.set_trace()
    #trired = np.zeros(numpatch*4).reshape(numpatch,4)
    trired = np.zeros(numpatch*2*3).reshape(numpatch*2,3)#save triangular dislocation
    k = 0
    #trired = []
    #we still output indexs of triangular dislocation, to meet the calculation of cutde
     
    for i in range(0,numpatch):
            
            trired[2*i,:] =   np.array([(i+1)*4-4, (i+1)*4-3, (i+1)*4-1])

            trired[2*i+1,:] = np.array([(i+1)*4-4, (i+1)*4-1, (i+1)*4-2])  
    #for i in range(0,numpatch):
    #        trired[i,:] = np.array([(i+1)*4-4, (i+1)*4-3,(i+1)*4-1,(i+1)*4-2])
    #print(trired)
    #print(trired.shape)
    
    return p,q,r,trired,xfault,yfault,zfault

def makemesh_rectangular_source_multi_segment_new(segment_xyz,dip_of_each_segment,width_of_segment):
    '''
    new: added by wgg, 26/03/2025, this function outputs indices of rectangular dislocations rather than triangular dislocations
    this function aims to create multi rectangular source based on segmentation of surface rupture traces
    '''
    from math import pi   
    import numpy as np
    import pdb
    #the number of segments
    numseg = len(segment_xyz)
    #crate a matrix to save coordinate for all corners of rectangular source
    #four corners for each rectangular source
    xfault = np.zeros((2,2*numseg))
    yfault = np.zeros((2,2*numseg))
    zfault = np.zeros((2,2*numseg))

    for i in range(0,numseg):
        surf_xyz = segment_xyz[i]
        # 1...4 
        # .   .
        # 2...3
        x1 = surf_xyz[0,0]
        y1 = surf_xyz[0,1]
        z1 = surf_xyz[0,2]

        x4 = surf_xyz[1,0]
        y4 = surf_xyz[1,1]
        z4 = surf_xyz[1,2]

        #calculate strike
        # strike = 90 - np.arctan((y4 - y1)/(x4 - x1))*180/pi
        strike = calc_bearing_north(x1,y1,x4,y4)
        # print(strike)
        dip = dip_of_each_segment[i]
        width = width_of_segment[i]

        (x2,y2,z2),(x3,y3,z3)=calculate_fault_base((x1,y1,z1), (x4,y4,z4), dip, width)
        # pdb.set_trace()
        # x2 = x1 + width*np.cos(dip*pi/180)*np.cos(strike*pi/180)
        # y2 = y1 - width*np.cos(dip*pi/180)*np.sin(strike*pi/180)
        # z2 = z1 - width*np.sin(dip*pi/180)

        # x3 = x4 + width*np.cos(dip*pi/180)*np.cos(strike*pi/180)
        # y3 = y4 - width*np.cos(dip*pi/180)*np.sin(strike*pi/180)
        # z3 = z4 - width*np.sin(dip*pi/180)

        xfault[0,2*i]   = x1
        xfault[0,2*i+1] = x4
        xfault[1,2*i]   = x2
        xfault[1,2*i+1] = x3

        yfault[0,2*i] = y1
        yfault[0,2*i+1] = y4
        yfault[1,2*i] = y2
        yfault[1,2*i+1] = y3

        zfault[0,2*i] = z1
        zfault[0,2*i+1] = z4
        zfault[1,2*i] = z2
        zfault[1,2*i+1] = z3

    p = (xfault.T).reshape(-1,1)
    q = (yfault.T).reshape(-1,1)
    r = (zfault.T).reshape(-1,1)
    #pdb.set_trace()

    rowp = xfault.shape[0]
    colp = xfault.shape[1]

    numpatch = numseg
    #pdb.set_trace()
    trired = np.zeros(numpatch*4).reshape(numpatch,4)
    # trired = np.zeros(numpatch*2*3).reshape(numpatch*2,3)#save triangular dislocation
    k = 0
    #trired = []
    #we still output indexs of triangular dislocation, to meet the calculation of cutde
     
    # for i in range(0,numpatch):
            
    #         trired[2*i,:] =   np.array([(i+1)*4-4, (i+1)*4-3, (i+1)*4-1])

    #         trired[2*i+1,:] = np.array([(i+1)*4-4, (i+1)*4-1, (i+1)*4-2])  
    for i in range(0,numpatch):
           trired[i,:] = np.array([(i+1)*4-4, (i+1)*4-3,(i+1)*4-1,(i+1)*4-2])
    #print(trired)
    #print(trired.shape)
    
    return p,q,r,trired,xfault,yfault,zfault

import math 
 
def calc_bearing_north(xA, yA, xB, yB):
    '''
    written by deepseek
    计算A到B方向与正北(y轴正方向)顺时针夹角
    '''
    dx = xB - xA 
    dy = yB - yA 
    
    # 计算弧度（注意参数顺序为dx, dy）
    radians = math.atan2(dx,  dy)
    
    # 转换为角度 
    degrees = math.degrees(radians) 
    
    # 转换到0-360度范围 
    bearing = degrees if degrees >= 0 else 360 + degrees 
    return bearing 

import numpy as np 
import math 
 
def calculate_fault_base(A, B, dip_deg, width):
    '''
    wirtten by deepseek
    直接输入断层顶部端点坐标，返回底部端点C、D坐标 
    :param A: 元组(xA, yA, 0)
    :param B: 元组(xB, yB, 0)
    :param dip_deg: 倾角（角度）
    :param width: 倾向宽度 
    :return: (C, D) 底部端点坐标元组 
    '''
    # 转换为numpy数组 
    A = np.array(A) 
    B = np.array(B) 
    
    # 计算走向向量（二维XY平面）
    strike_vector = B - A 
    strike_xy = strike_vector[:2]  # 提取XY分量 
    strike_dir = strike_xy / np.linalg.norm(strike_xy)   # 单位化 
    
    # 计算倾向方向（右旋法则，顺时针旋转90度）
    dip_dir_xy = np.array([strike_dir[1],  -strike_dir[0]])  # 二维旋转 
    
    # 三维位移计算 
    dip_rad = math.radians(dip_deg) 
    horizontal = width * math.cos(dip_rad)   # 水平位移 
    vertical = -width * math.sin(dip_rad)     # 垂直位移（向下为负）
    
    # 构造三维位移向量 
    displacement = np.array([ 
        dip_dir_xy[0] * horizontal,
        dip_dir_xy[1] * horizontal,
        vertical 
    ])
    
    # 计算底部端点 
    C = A + displacement 
    D = B + displacement 
    
    return tuple(np.round(C,  4)), tuple(np.round(D,  4))

def makemesh_multi_rectangular_sources(x_east,y_north,centri_depth,strike,dip,length,width):
    #combine geometric parameters of multiple planes
    import numpy as np
    import pdb
    #for the frist plane
    p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source(x_east[0],y_north[0],centri_depth[0],strike[0],dip[0],length[0],width[0])
    #over all planes
    for i in range(1,len(x_east)):
        p_,q_,r_,trired_,xfau,yfau,zfau = makemesh_rectangular_source(x_east[i],y_north[i],centri_depth[i],strike[i],dip[i],length[i],width[i])
        #indices in trired_ need to be updated
        # pdb.set_trace()
        trired = np.vstack([trired,trired_+len(p)])
        # np.append(trired,trired_+len(p))
        p = np.append(p,p_)
        q = np.append(q,q_)
        r = np.append(r,r_)
    p = p.reshape(-1,1) #1D to 2D
    q = q.reshape(-1,1)
    r = r.reshape(-1,1)
    return p,q,r,trired



def makemesh_rectangular_source(x_east,y_north,centri_depth,strike,dip,length,width):
    
    from math import pi
    import numpy as np
    import pdb
    #fault plane
    #tl...tr
    #.    .
    #bl...br
    #this function determine the geometry of a rectangular_source
    #3D coordinates for fault centroid 
    X0 = x_east
    Y0 = y_north
    Z0 = -centri_depth
    #calculate top middle point for the fault plane
    d = width/2*np.sin(dip*pi/180)
    Ztm = Z0 + d
    h = width/2*np.cos(dip*pi/180)
    Xtm = X0 + h*np.cos((180-strike)*pi/180)
    Ytm = Y0 + h*np.sin((180-strike)*pi/180)

    #calculate top corners for the fault plane
    #top left
    Xtl = Xtm - length/2*np.cos((strike-90)*pi/180)
    Ytl = Ytm + length/2*np.sin((strike-90)*pi/180)
    Ztl = Ztm
    #top right
    Xtr = Xtm + length/2*np.cos((strike-90)*pi/180)
    Ytr = Ytm - length/2*np.sin((strike-90)*pi/180)
    Ztr = Ztm

    #calculate bottom middle point for the fault plane
    Zbm = Z0 - d
    Xbm = X0 - h*np.cos((180-strike)*pi/180)
    Ybm = Y0 - h*np.sin((180-strike)*pi/180)
    #%calculate bottom corners for the fault plane
    #%bottom left
    Xbl = Xbm - length/2*np.cos((strike-90)*pi/180)
    Ybl = Ybm + length/2*np.sin((strike-90)*pi/180)
    Zbl = Zbm 
    #bottom right
    Xbr = Xbm + length/2*np.cos((strike-90)*pi/180)
    Ybr = Ybm - length/2*np.sin((strike-90)*pi/180)
    Zbr = Zbm


    # # 示例使用,by deepseek
    # result = calculate_fault_corners(
    # x_east, y_north, centri_depth,
    # strike, dip, 
    # length, width  # width=6√2≈8.485 
    # )
    # # pdb.set_trace()
    xfault = np.zeros((2,2))
    yfault = np.zeros((2,2))
    zfault = np.zeros((2,2))

    xfault[0,0] = Xtl
    xfault[0,1] = Xtr
    xfault[1,0] = Xbl 
    xfault[1,1] = Xbr

    yfault[0,0] = Ytl
    yfault[0,1] = Ytr
    yfault[1,0] = Ybl
    yfault[1,1] = Ybr

    zfault[0,0] = Ztl
    zfault[0,1] = Ztr
    zfault[1,0] = Zbl
    zfault[1,1] = Zbr

    p = (xfault.T).reshape(-1,1)
    q = (yfault.T).reshape(-1,1)
    r = (zfault.T).reshape(-1,1)
    #pdb.set_trace()

    rowp = xfault.shape[0]
    colp = yfault.shape[1]

    numpatch = 2*((rowp-1)*(colp-1))
    #pdb.set_trace()

    # trired = np.zeros(numpatch*3).reshape(numpatch,3)
    # k = 0
    #trired = [],this will output the connection order for two triangular patches
    # for i in range(0,colp-1):
    #     for j in range(0,rowp-1):

    #         trired[k,:]   = np.array([i*rowp+j, i*rowp+j+1, (i+1)*rowp+j+1])

    #         trired[k+1,:] = np.array([i*rowp+j, (i+1)*rowp+j+1, (i+1)*rowp+j])

    #         k = k +2
    #alternatively, we can output the connection order for single rectangular patch
    numpatch = 1
    trired = np.zeros(numpatch*4).reshape(numpatch,4)
    k = 0
    # pdb.set_trace()
    for i in range(0,colp-1):
        for j in range(0,rowp-1):
            trired[k,:]   = np.array([i*rowp+j, i*rowp+j+1, (i+1)*rowp+j+1, (i+1)*rowp+j])
            # trired[k,:]   = np.array([i*rowp+j, i*rowp+j+1, (i+1)*rowp+j+1])

            # trired[k+1,:] = np.array([i*rowp+j, (i+1)*rowp+j+1, (i+1)*rowp+j])

            k = k +2   
    

    return p,q,r,trired,xfault,yfault,zfault


def makemesh_quadrilateral_source(x_east, y_north, centri_depth, strike, dip, length, width, lambda1, lambda2):
    """
    Create an arbitrary quadrilateral fault plane geometry defined by two
    intersecting diagonals.

    The quadrilateral is defined by its two diagonals intersecting at point K
    (the input x_east, y_north, centri_depth):
    - Diagonal AC lies along the strike direction, with K dividing it.
      KA = lambda1 * length  (A is opposite to strike direction)
      KC = (1 - lambda1) * length  (C is along strike direction)
    - Diagonal BD lies along the dip direction, with K dividing it.
      KB = lambda2 * width  (B is along down-dip direction)
      KD = (1 - lambda2) * width  (D is along up-dip direction)

    The fault surface is decomposed into two triangles by the diagonal AC:
    ACD and ABC.

    Parameters
    ----------
    x_east : float
        East coordinate of intersection point K (diagonal center)
    y_north : float
        North coordinate of intersection point K
    centri_depth : float
        Depth of intersection point K (positive downward)
    strike : float
        Strike angle in degrees (clockwise from North)
    dip : float
        Dip angle in degrees
    length : float
        Total length along strike direction (distance AC)
    width : float
        Total width along dip direction (distance BD)
    lambda1 : float
        Ratio KA / length, where A is opposite to strike direction.
        Range [0, 1].
    lambda2 : float
        Ratio KB / width, where B is along down-dip direction.
        Range [0, 1].

    Returns
    -------
    p : ndarray (4, 1)
        Flattened east coordinates of 4 vertices [A, B, C, D]
    q : ndarray (4, 1)
        Flattened north coordinates of 4 vertices [A, B, C, D]
    r : ndarray (4, 1)
        Flattened depth coordinates of 4 vertices [A, B, C, D]
    trired : ndarray (2, 3)
        Triangle connectivity indices: ACD, ABC
    xfault : ndarray (2, 2)
        2x2 array of east coordinates for A, B, C, D
    yfault : ndarray (2, 2)
        2x2 array of north coordinates for A, B, C, D
    zfault : ndarray (2, 2)
        2x2 array of depth coordinates for A, B, C, D
    """
    from math import pi, sin, cos
    import numpy as np

    # Convert angles to radians
    S = strike * pi / 180.0
    D = dip * pi / 180.0

    # Intersection point K
    X0 = x_east
    Y0 = y_north
    Z0 = -centri_depth

    # ---- Unit vectors ----
    # Strike direction (horizontal): points from A to C
    strike_dx = sin(S)
    strike_dy = cos(S)

    # Up-dip direction (3D): from centroid towards the ground surface
    # horizontal component: perpendicular to strike, rotated counter-clockwise
    updip_dx = -cos(S) * cos(D)
    updip_dy =  sin(S) * cos(D)
    updip_dz =  sin(D)

    # Down-dip direction (3D): from centroid towards depth
    downdip_dx =  cos(S) * cos(D)
    downdip_dy = -sin(S) * cos(D)
    downdip_dz = -sin(D)

    # ---- Compute four vertices ----
    # A: opposite to strike direction, KA = lambda1 * length
    Xa = X0 - lambda1 * length * strike_dx
    Ya = Y0 - lambda1 * length * strike_dy
    Za = Z0

    # C: along strike direction, KC = (1 - lambda1) * length
    Xc = X0 + (1.0 - lambda1) * length * strike_dx
    Yc = Y0 + (1.0 - lambda1) * length * strike_dy
    Zc = Z0

    # B: along down-dip direction, KB = lambda2 * width
    Xb = X0 + lambda2 * width * downdip_dx
    Yb = Y0 + lambda2 * width * downdip_dy
    Zb = Z0 + lambda2 * width * downdip_dz

    # D: along up-dip direction, KD = (1 - lambda2) * width
    Xd = X0 + (1.0 - lambda2) * width * updip_dx
    Yd = Y0 + (1.0 - lambda2) * width * updip_dy
    Zd = Z0 + (1.0 - lambda2) * width * updip_dz

    # ---- Store in 2x2 arrays (matching makemesh_rectangular_source format) ----
    xfault = np.zeros((2, 2))
    yfault = np.zeros((2, 2))
    zfault = np.zeros((2, 2))

    xfault[0, 0] = Xa
    xfault[0, 1] = Xc
    xfault[1, 0] = Xb
    xfault[1, 1] = Xd

    yfault[0, 0] = Ya
    yfault[0, 1] = Yc
    yfault[1, 0] = Yb
    yfault[1, 1] = Yd

    zfault[0, 0] = Za
    zfault[0, 1] = Zc
    zfault[1, 0] = Zb
    zfault[1, 1] = Zd

    # ---- Flatten coordinates (column-major via .T, matching original function) ----
    # After xfault.T.reshape(-1,1): order is A, B, C, D
    p = (xfault.T).reshape(-1, 1)
    q = (yfault.T).reshape(-1, 1)
    r = (zfault.T).reshape(-1, 1)

    # ---- Triangle connectivity ----
    # Vertex indices: A=0, B=1, C=2, D=3
    # Two triangles sharing diagonal AC: ACD, ABC
    trired = np.zeros((2, 3), dtype=int)
    trired[0, :] = [0, 2, 3]  # A, C, D
    trired[1, :] = [0, 1, 2]  # A, B, C

    return p, q, r, trired, xfault, yfault, zfault


def makemesh_rhombus_source(x_east, y_north, centri_depth, strike, dip, length_bd, delta_l, theta):
    """
    Create a rhombus fault plane geometry symmetric about its two diagonals AC
    and BD, which are perpendicular to each other, intersect at point K (the
    input x_east, y_north, centri_depth) and bisect each other (KA = KC, KB = KD).

    - Diagonal AC: its direction lies on the fault plane and forms an angle theta
      with the strike direction. theta is measured counter-clockwise from the
      strike direction to the AC direction as viewed from the hanging wall toward
      the footwall (theta = 0 -> AC along strike; theta = 90 -> AC perpendicular
      to strike, along up-dip; theta = 180 -> AC opposite to strike; negative
      theta -> clockwise rotation).
      KA = KC = length_ac/2, with length_ac = length_bd + delta_l (delta_l >= 0,
      so that AC >= BD).
    - Diagonal BD: perpendicular to AC on the fault plane, KB = KD = length_bd/2.
      B is chosen on the side that coincides with the down-dip direction when
      theta = 0, D on the up-dip side.

    The fault surface is decomposed into two triangles by the diagonal AC:
    ACD and ABC.

    Parameters
    ----------
    x_east : float
        East coordinate of intersection point K (diagonal center)
    y_north : float
        North coordinate of intersection point K
    centri_depth : float
        Depth of intersection point K (positive downward)
    strike : float
        Strike angle in degrees (clockwise from North)
    dip : float
        Dip angle in degrees
    length_bd : float
        Total length of diagonal BD (km)
    delta_l : float
        Non-negative increment (km); diagonal AC has length length_bd + delta_l
    theta : float
        Angle in degrees from the strike direction to the AC direction,
        counter-clockwise as viewed from the hanging wall toward the footwall

    Returns
    -------
    p : ndarray (4, 1)
        Flattened east coordinates of 4 vertices [A, B, C, D]
    q : ndarray (4, 1)
        Flattened north coordinates of 4 vertices [A, B, C, D]
    r : ndarray (4, 1)
        Flattened depth coordinates of 4 vertices [A, B, C, D]
    trired : ndarray (2, 3)
        Triangle connectivity indices: ACD, ABC
    xfault : ndarray (2, 2)
        2x2 array of east coordinates for A, B, C, D
    yfault : ndarray (2, 2)
        2x2 array of north coordinates for A, B, C, D
    zfault : ndarray (2, 2)
        2x2 array of depth coordinates for A, B, C, D
    """
    from math import pi, sin, cos
    import numpy as np

    # Convert angles to radians
    S = strike * pi / 180.0
    D = dip * pi / 180.0
    T = theta * pi / 180.0

    # Intersection point K
    X0 = x_east
    Y0 = y_north
    Z0 = -centri_depth

    # ---- Unit vectors on the fault plane ----
    # Strike direction (horizontal)
    strike_dx = sin(S)
    strike_dy = cos(S)
    strike_dz = 0.0

    # Up-dip direction (3D): from K towards the ground surface
    updip_dx = -cos(S) * cos(D)
    updip_dy =  sin(S) * cos(D)
    updip_dz =  sin(D)

    # Diagonal AC direction: strike rotated by theta on the fault plane
    # (counter-clockwise as viewed from the hanging wall toward the footwall)
    ac_dx = cos(T) * strike_dx + sin(T) * updip_dx
    ac_dy = cos(T) * strike_dy + sin(T) * updip_dy
    ac_dz = cos(T) * strike_dz + sin(T) * updip_dz

    # Diagonal BD direction: perpendicular to AC on the fault plane,
    # equal to the strike rotated by (theta - 90); coincides with the
    # down-dip direction when theta = 0
    bd_dx = sin(T) * strike_dx - cos(T) * updip_dx
    bd_dy = sin(T) * strike_dy - cos(T) * updip_dy
    bd_dz = sin(T) * strike_dz - cos(T) * updip_dz

    # Half-lengths of the two diagonals (they bisect each other)
    length_ac = length_bd + delta_l
    KA = 0.5 * length_ac
    KB = 0.5 * length_bd

    # ---- Compute four vertices ----
    # A: opposite to the AC direction
    Xa = X0 - KA * ac_dx
    Ya = Y0 - KA * ac_dy
    Za = Z0 - KA * ac_dz

    # C: along the AC direction
    Xc = X0 + KA * ac_dx
    Yc = Y0 + KA * ac_dy
    Zc = Z0 + KA * ac_dz

    # B: along the BD direction (down-dip when theta = 0)
    Xb = X0 + KB * bd_dx
    Yb = Y0 + KB * bd_dy
    Zb = Z0 + KB * bd_dz

    # D: opposite to the BD direction (up-dip when theta = 0)
    Xd = X0 - KB * bd_dx
    Yd = Y0 - KB * bd_dy
    Zd = Z0 - KB * bd_dz

    # ---- Store in 2x2 arrays (matching makemesh_quadrilateral_source format) ----
    xfault = np.zeros((2, 2))
    yfault = np.zeros((2, 2))
    zfault = np.zeros((2, 2))

    xfault[0, 0] = Xa
    xfault[0, 1] = Xc
    xfault[1, 0] = Xb
    xfault[1, 1] = Xd

    yfault[0, 0] = Ya
    yfault[0, 1] = Yc
    yfault[1, 0] = Yb
    yfault[1, 1] = Yd

    zfault[0, 0] = Za
    zfault[0, 1] = Zc
    zfault[1, 0] = Zb
    zfault[1, 1] = Zd

    # ---- Flatten coordinates (column-major via .T, matching original function) ----
    # After xfault.T.reshape(-1,1): order is A, B, C, D
    p = (xfault.T).reshape(-1, 1)
    q = (yfault.T).reshape(-1, 1)
    r = (zfault.T).reshape(-1, 1)

    # ---- Triangle connectivity ----
    # Vertex indices: A=0, B=1, C=2, D=3
    # Two triangles sharing diagonal AC: ACD, ABC
    trired = np.zeros((2, 3), dtype=int)
    trired[0, :] = [0, 2, 3]  # A, C, D
    trired[1, :] = [0, 1, 2]  # A, B, C

    return p, q, r, trired, xfault, yfault, zfault


import math

def calculate_fault_corners(x_east, y_north, centri_depth, strike, dip, length, width):
    '''
    created by deepseek, 20250330
    计算矩形断层平面四个角点的三维坐标 
    返回格式：{ "top_edge": [顶部右端点, 顶部左端点], "bottom_edge": [底部右端点, 底部左端点] }
    '''
    strike_rad = math.radians(strike) 
    dip_rad = math.radians(dip) 
    
    def calculate_point(dl, dw):
        east = x_east + dl*math.sin(strike_rad)  + dw*math.cos(dip_rad)*math.cos(strike_rad) 
        north = y_north + dl*math.cos(strike_rad)  - dw*math.cos(dip_rad)*math.sin(strike_rad) 
        depth = centri_depth + dw*math.sin(dip_rad) 
        return (round(east,3), round(north,3), round(depth,3))
    
    return {
        "top_edge": [
            calculate_point(length/2, -width/2),  # 顶部右端点 
            calculate_point(-length/2, -width/2)   # 顶部左端点 
        ],
        "bottom_edge": [
            calculate_point(length/2, width/2),     # 底部右端点 
            calculate_point(-length/2, width/2)     # 底部左端点 
        ]
    }
 
 


def makemesh_masterfault(maxdep,model,surftrace,disct_z):
    #make discrete patchs,this is suitable when surface trace is arbitrary curve
    #input parameters:
    #maxdep, max depth for faults (km)
    #model,[D1 D2 S1 S2]
    #surftrace,N*3(x,y,z) arrays for surface traces
    #disct_z,number of patchs along dip
    #return parameters:
    #p,q,r,trired,ang,xfault,yfault,zfault
    import numpy as np
    from scipy import integrate
    from scipy.optimize import least_squares as lsq
    import math
    import pdb
    import time

    a = model[0]/100
    b = model[1]/100
    amod1 = model[2]
    amod2 = model[3]/10


    xdata = surftrace[:,0]
    ydata = surftrace[:,1]
    zsurf = surftrace[:,2]

    num_x =  xdata.shape[0]
    strike = np.zeros(num_x)
    #strikes for started and ended points are preferentially determined
    strike[0] = 90 - np.arctan((ydata[1]-ydata[0])/(xdata[1]-xdata[0]))*180/math.pi
    strike[num_x-1] = 90 - np.arctan((ydata[num_x-1]-ydata[num_x-2])/(xdata[num_x-1]-xdata[num_x-2]))*180/math.pi
    for i in range(1,num_x-1):
        strike1 = 90 - np.arctan((ydata[i]-ydata[i-1])/(xdata[i]-xdata[i-1]))*180/math.pi
        strike2 = 90 - np.arctan((ydata[i+1]-ydata[i])/(xdata[i+1]-xdata[i]))*180/math.pi
        strike[i] = 0.5*(strike1 + strike2)

    # this part is to fix bug when a == 0
    if a==0:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c   = xi1 - b*zi1
            pol = np.poly1d([b,c])
            pol_diff = np.polyder(pol,1)
            integrad =  np.sqrt((pol_diff[0])**2+1)
            fulllen = integrad*zi2 - integrad*zi1
            length = lambda z:integrad*z

            seglen = abs(fulllen/disct_z)

            zinc = np.zeros(disct_z+1)
            zinc[0] = zi1
            for kl in range(0,disct_z):
                if kl == 0:
                    func = integrad*zi1-seglen
                else:
                    func = length(zinc[kl])-seglen
                F = lambda z:length(z)-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
    else:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c = xi1 - a*zi1**2 - b*zi1
            xi2 = a*zi2**2 + b*zi2 + c
            pol = np.poly1d([a,b,c])
            #pdb.set_trace()
            pol_diff = np.polyder(pol,1)
            integrad = lambda z: np.sqrt((pol_diff[1]*z+pol_diff[0])**2+1)
            fulllen = integrate.quad(integrad,zi1,zi2)
            fulllen = fulllen[0]
            length = lambda z: integrate.quad(integrad,0,z)

            seglen = abs(fulllen/disct_z)

            zinc = np.zeros(disct_z+1)
            zinc[0] = zi1
            #pdb.set_trace()
            for kl in range(0,disct_z):
                if kl == 0:
                    func = integrate.quad(integrad,0,zi1)[0] -seglen
                else:
                    func = length(zinc[kl])[0]-seglen
                F = lambda z:length(z)[0]-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
                xinc = a*zinc**2+b*zinc+c
                #print(xinc)
                #pdb.set_trace()
    # number of patchs along strike 
    disct_x = num_x -1
    # to save rectangle vertex
    xfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    yfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    zfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    for i in range(0,disct_x+1):
        x_surf = xdata[i]
        y_surf = ydata[i]
        if i == 0:
            pol = np.array([a,b,c])
        else:
            pd = x_surf - xdata[0]
            pol = np.array([a,b,c])
            pol[2]=pol[2]+pd
        xinc = np.polyval(pol,zinc)
        xinc[0] = x_surf
        stri = np.mean(strike)
        #direction of the polynomial curve
        dirn = stri + 90
        if dirn > 0 and dirn <= 90:
            dirn = 90 - dirn
        elif dirn > 90 and dirn <= 270:
            dirn = -(dirn - 90)
        elif dirn >270 and dirn <= 360:
            dirn = 180- (dirn- 270)
        yinc = np.zeros(len(xinc))
        yinc[0] = y_surf
        for j in range(1,len(xinc)):
            yinc[j] = np.tan(dirn*math.pi/180)*(xinc[j]-xinc[0]) + yinc[0]
        xfault[:,i] = xinc
        yfault[:,i] = yinc
        zfault[:,i] = zinc
    p1 = np.array([xfault[-1, 0], yfault[-1, 0]])
    p2 = np.array([xfault[-1,-1], yfault[-1,-1]])

    p1ref = findpoint(p1,p2,p1)# coordinate transform
    p2ref = findpoint(p1,p2,p2)
    
    #------amod1 and amod2 conrol curve------
    diffx = np.zeros(disct_x)
    diffy = np.zeros(disct_x)
    botfaultx = np.zeros(disct_x)
    botfaulty = np.zeros(disct_x)
    #pdb.set_trace()
    for i in range(1,disct_x):
        top = np.zeros(2)
        bottom = np.zeros(2)
        top[0] = xfault[0,i]
        top[1] = yfault[0,i]
        bottom[0] = xfault[-1,i]
        bottom[1] = yfault[-1,i]

        topref    = findpoint(p1,p2,top)
        bottomref = findpoint(p1,p2,bottom)
        #pdb.set_trace()
        # Apol = (topref[1] - bottomref[1])/(topref[0]-bottomref[0])
        
        # optionally modify
        denominator = topref[0] - bottomref[0]
        if abs(denominator) < 1e-10:  # Small threshold
            Apol = (topref[1] - bottomref[1])/1e-10 
        else:
            Apol = (topref[1] - bottomref[1])/denominator
         
                
        Bpol  = topref[1] - Apol*topref[0]
        #print(Apol)
        #along strike is just as a line,our line is perpendicular to the strike  
        if Apol == float('inf') or Bpol == float('inf') or Apol > 1e10 or Bpol > 1e10 or np.isnan(Apol):
            xfault_newref = topref[0]
            #print('ok')
            yfault_newref = amod2*(xfault_newref)*(xfault_newref-amod1)*(xfault_newref-2)
        else:
            #print(model)
            #pdb.set_trace()
            polsolve = np.zeros(4)
            polsolve[0] = amod2
            polsolve[1] = -(2+amod1)*amod2
            polsolve[2] = (amod1*amod2*2- Apol)
            polsolve[3] = -Bpol
            solx = np.roots(polsolve)#only return real number
            #print(solx)
            ind = np.where((solx>0) & (solx< 2) & (solx.imag == 0))
            indreal = ind[0].astype('int') # because index is int
            #print(indreal)
            #if indreal.size > 0:
            #xfault_newref = np.zeros(indreal.size,0)
            xfault_newref = np.full_like(indreal,0).astype('float') #because coord is float
            for k in range(indreal.size):
                xfault_newref[k] = solx[indreal[k]].real
            #if indreal.size >0:
            #    indimag = np.where(imag(solx) ==0)
            #    indimag = indimag[0][0]
            #    xfault_newref = float(solx[indimag].real)
            #print(xfault_newref)
            xfault_newref   = min(xfault_newref)
            yfault_newref   = Apol*xfault_newref + Bpol
        xyfault_newref    = np.zeros(2)
        xyfault_newref[0] = xfault_newref
        xyfault_newref[1] = yfault_newref
        fault_new = reversefindpoint(p1,p2,xyfault_newref)
        xfault_new = fault_new[0].real
        yfault_new = fault_new[1].real

        botfaultx[i] = xfault_new
        botfaulty[i] = yfault_new
        diffx[i] = bottom[0] - xfault_new
        diffy[i] = bottom[1] - yfault_new
    #modified,2021/11/05
    #for i in range(1,disct_x+1):
    for i in range(1,disct_x):
        if i == disct_x:
            for j in range(1,disct_z+1):
                #pdb.set_trace()
                if j == disct_z:
                    xfault[j,i] = xfault[j,i]- 0.8*diffx[i-1]* (j-1)/(disct_z-1)
                    yfault[j,i] = yfault[j,i]- 0.8*diffy[i-1]* (j-1)/(disct_z-1)
                else:
                    xfault[j,i] = xfault[j,i]- diffx[i-1]* (j-1)/(disct_z-1)
                    yfault[j,i] = yfault[j,i]- diffy[i-1]* (j-1)/(disct_z-1)
        else:
            xfault[-1,i] = botfaultx[i]
            yfault[-1,i] = botfaulty[i]
            #for j in range(1,disct_z):
            #    xfault[j,i] = xfault[j,i]- diffx[i]* (j-1)/(disct_z-1)
            #    yfault[j,i] = yfault[j,i]- diffy[i]* (j-1)/(disct_z-1)
            # modified , 2021/12/26
            for j in range(0,disct_z):
                xfault[j,i] = xfault[j,i]- diffx[i]* (j)/(disct_z)
                yfault[j,i] = yfault[j,i]- diffy[i]* (j)/(disct_z)

    ang1=np.zeros(disct_z-1)
    j=0
    for i in range(1,disct_z):
        zdiff = abs(np.mean(zfault[i+1,:]) - np.mean(zfault[i,:]))
        xdiff = abs(np.mean(xfault[i+1,:]) - np.mean(xfault[i,:]))
        theta = np.arctan(zdiff/xdiff)*180/math.pi
        diffall = np.sqrt(diffx**2+diffy**2)

        if (theta > 40) or (max(diffall)>50):
            ang1[j] = 0
        else:
            ang1[j] = 1
        j = j + 1
    #print(ang1)

    c = np.where(ang1==0)

    if np.size(c) >0:
        ang = 0
    else:
        ang = 1

    #print(np.where(ang1==0))
    #print(len(np.where(ang1==0)))
    p = (xfault.T).reshape(-1,1)
    q = (yfault.T).reshape(-1,1)
    r = (zfault.T).reshape(-1,1)
    #pdb.set_trace()

    rowp = xfault.shape[0]
    colp = yfault.shape[1]

    numpatch = 2*((rowp-1)*(colp-1))
    #pdb.set_trace()

    trired = np.zeros(numpatch*3).reshape(numpatch,3)
    k = 0
    #trired = []
    for i in range(0,colp-1):
        for j in range(0,rowp-1):

            trired[k,:]   = np.array([i*rowp+j, i*rowp+j+1, (i+1)*rowp+j+1])

            trired[k+1,:] = np.array([i*rowp+j, (i+1)*rowp+j+1, (i+1)*rowp+j])

            k = k +2
    #print(trired)
    #print(trired.shape)

    return p,q,r,trired,ang,xfault,yfault,zfault


def makemesh_masterfault_onlydip(maxdep,model,surftrace,disct_z):
    #make discrete patchs,this is suitable when surface trace is arbitrary curve
    #input parameters:
    #maxdep, max depth for faults (km)
    #model,[D1 D2 S1 S2]
    #surftrace,N*3(x,y,z) arrays for surface traces
    #disct_z,number of patchs along dip
    #return parameters:
    #p,q,r,trired,ang,xfault,yfault,zfault
    import numpy as np
    from scipy import integrate
    from scipy.optimize import least_squares as lsq
    import math
    import pdb
    import time

    a = model[0]/100
    b = model[1]/100
    #amod1 = model[2]
    #amod2 = model[3]/10


    xdata = surftrace[:,0]
    ydata = surftrace[:,1]
    zsurf = surftrace[:,2]

    num_x =  xdata.shape[0]
    strike = np.zeros(num_x)
    #strikes for started and ended points are preferentially determined
    strike[0] = 90 - np.arctan((ydata[1]-ydata[0])/(xdata[1]-xdata[0]))*180/math.pi
    strike[num_x-1] = 90 - np.arctan((ydata[num_x-1]-ydata[num_x-2])/(xdata[num_x-1]-xdata[num_x-2]))*180/math.pi
    for i in range(1,num_x-1):
        strike1 = 90 - np.arctan((ydata[i]-ydata[i-1])/(xdata[i]-xdata[i-1]))*180/math.pi
        strike2 = 90 - np.arctan((ydata[i+1]-ydata[i])/(xdata[i+1]-xdata[i]))*180/math.pi
        strike[i] = 0.5*(strike1 + strike2)

    # this part is to fix bug when a == 0
    if a==0:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c   = xi1 - b*zi1
            pol = np.poly1d([b,c])
            pol_diff = np.polyder(pol,1)
            integrad =  np.sqrt((pol_diff[0])**2+1)
            fulllen = integrad*zi2 - integrad*zi1
            length = lambda z:integrad*z

            seglen = abs(fulllen/disct_z)

            zinc = np.zeros(disct_z+1)
            zinc[0] = zi1
            for kl in range(0,disct_z):
                if kl == 0:
                    func = integrad*zi1-seglen
                else:
                    func = length(zinc[kl])-seglen
                F = lambda z:length(z)-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
    else:
        for i in range(0,1):
            xi1 = xdata[i]
            zi1 = zsurf[0]
            zi2 = -maxdep
            c = xi1 - a*zi1**2 - b*zi1
            xi2 = a*zi2**2 + b*zi2 + c
            pol = np.poly1d([a,b,c])
            #pdb.set_trace()
            pol_diff = np.polyder(pol,1)
            integrad = lambda z: np.sqrt((pol_diff[1]*z+pol_diff[0])**2+1)
            fulllen = integrate.quad(integrad,zi1,zi2)
            fulllen = fulllen[0]
            length = lambda z: integrate.quad(integrad,0,z)

            seglen = abs(fulllen/disct_z)

            zinc = np.zeros(disct_z+1)
            zinc[0] = zi1
            #pdb.set_trace()
            for kl in range(0,disct_z):
                if kl == 0:
                    func = integrate.quad(integrad,0,zi1)[0] -seglen
                else:
                    func = length(zinc[kl])[0]-seglen
                F = lambda z:length(z)[0]-func
                zinc[kl+1] = lsq(F,-10,method='lm')['x']
                xinc = a*zinc**2+b*zinc+c
                #print(xinc)
                #pdb.set_trace()
    # number of patchs along strike 
    disct_x = num_x -1
    # to save rectangle vertex
    xfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    yfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    zfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    for i in range(0,disct_x+1):
        x_surf = xdata[i]
        y_surf = ydata[i]
        if i == 0:
            pol = np.array([a,b,c])
        else:
            pd = x_surf - xdata[0]
            pol = np.array([a,b,c])
            pol[2]=pol[2]+pd
        xinc = np.polyval(pol,zinc)
        xinc[0] = x_surf
        stri = np.mean(strike)
        #direction of the polynomial curve
        dirn = stri + 90
        if dirn > 0 and dirn <= 90:
            dirn = 90 - dirn
        elif dirn > 90 and dirn <= 270:
            dirn = -(dirn - 90)
        elif dirn >270 and dirn <= 360:
            dirn = 180- (dirn- 270)
        yinc = np.zeros(len(xinc))
        yinc[0] = y_surf
        for j in range(1,len(xinc)):
            yinc[j] = np.tan(dirn*math.pi/180)*(xinc[j]-xinc[0]) + yinc[0]
        xfault[:,i] = xinc
        yfault[:,i] = yinc
        zfault[:,i] = zinc

     
    ang = 0
    #print(np.where(ang1==0))
    #print(len(np.where(ang1==0)))
    p = (xfault.T).reshape(-1,1)
    q = (yfault.T).reshape(-1,1)
    r = (zfault.T).reshape(-1,1)
    #pdb.set_trace()

    rowp = xfault.shape[0]
    colp = yfault.shape[1]

    numpatch = 2*((rowp-1)*(colp-1))
    #pdb.set_trace()

    trired = np.zeros(numpatch*3).reshape(numpatch,3)
    k = 0
    #trired = []
    for i in range(0,colp-1):
        for j in range(0,rowp-1):

            trired[k,:]   = np.array([i*rowp+j, i*rowp+j+1, (i+1)*rowp+j+1])

            trired[k+1,:] = np.array([i*rowp+j, (i+1)*rowp+j+1, (i+1)*rowp+j])

            k = k +2
    #print(trired)
    #print(trired.shape)

    return p,q,r,trired,ang,xfault,yfault,zfault





def makemesh_slavefault(model,surftrace1,surftrace2,disct_z,xfault,yfault,zfault,con_point):
    #
    #
    #%**********
    #% inputed parameters
    #% maxdep: max depth of fault plane
    #% model:[S1 S2]
    #% surftrace1 master fault: [surf_x surf_y surf_z]
    #% surftrace2 slave  fault: [surf_x surf_y surf_z]
    #% disct_z,this should be same as the master fault: number of patchs along
    #% dip
    #% con_point: which number for connected point between two faults(note: stated point is 1)
    #%**********
    
    import numpy as np
    from scipy import integrate
    from scipy.optimize import least_squares as lsq
    import math
    import pdb
    import time   
    
    amod1 = model[0]
    amod2 = model[1]/10
    
    num_trace_point = surftrace2.shape[0] 
    xdata = np.append(surftrace1[con_point-1,0],surftrace2[1:num_trace_point,0])
    ydata = np.append(surftrace1[con_point-1,1],surftrace2[1:num_trace_point,1])
    zsurf = np.append(surftrace1[con_point-1,2],surftrace2[1:num_trace_point,2])
    #pdb.set_trace()
     
    num_x = xdata.shape[0]
    strike = np.zeros(num_x)
    #strikes for started and ended points are preferentially determined
    strike[0] = 90 - np.arctan((ydata[1]-ydata[0])/(xdata[1]-xdata[0]))*180/math.pi
    strike[num_x-1] = 90 - np.arctan((ydata[num_x-1]-ydata[num_x-2])/(xdata[num_x-1]-xdata[num_x-2]))*180/math.pi
    for i in range(1,num_x-1):
        strike1 = 90 - np.arctan((ydata[i]-ydata[i-1])/(xdata[i]-xdata[i-1]))*180/math.pi
        strike2 = 90 - np.arctan((ydata[i+1]-ydata[i])/(xdata[i+1]-xdata[i]))*180/math.pi
        strike[i] = 0.5*(strike1 + strike2)
    

    #%determine curve along dip
    x0 = xfault[:,con_point-1]
    y0 = yfault[:,con_point-1]
    z0 = zfault[:,con_point-1]

    # number of patchs along strike
    disct_x = num_x -1
    # to save rectangle vertex
    xfault_s = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    yfault_s = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
    zfault_s = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)

    for i in range(0,disct_x+1):
        x_surf = xdata[i]
        y_surf = ydata[i]

        if i == 0:
            c = 0
            d = 0
            xfault_s[:,i]=x0
            yfault_s[:,i]=y0
            zfault_s[:,i]=z0
            continue
        else:
            px = x_surf - xdata[0]
            py = y_surf - ydata[0]
            
        
        xinc = x0+px
        xinc[0] = x_surf
        yinc = y0+py
        yinc[0] = y_surf
        
        xfault_s[:,i] = xinc
        yfault_s[:,i] = yinc
        zfault_s[:,i] = z0

    p1 = np.array([xfault_s[-1, 0], yfault_s[-1, 0]])
    p2 = np.array([xfault_s[-1,-1], yfault_s[-1,-1]])

    #------amod1 and amod2 conrol curve------
    diffx = np.zeros(disct_x)
    diffy = np.zeros(disct_x)
    botfaultx = np.zeros(disct_x)
    botfaulty = np.zeros(disct_x)
    #pdb.set_trace()
    for i in range(1,disct_x):
        top = np.zeros(2)
        bottom = np.zeros(2)
        top[0] = xfault_s[0,i]
        top[1] = yfault_s[0,i]
        bottom[0] = xfault_s[-1,i]
        bottom[1] = yfault_s[-1,i]

        topref    = findpoint(p1,p2,top)
        bottomref = findpoint(p1,p2,bottom)

        Apol = (topref[1] - bottomref[1])/(topref[0]-bottomref[0])
        Bpol  = topref[1] - Apol*topref[0]
        #print(Apol)
        #along strike is just as a line,our line is perpendicular to the strike  
        if Apol == float('inf') or Bpol == float('inf') or Apol > 1e10 or Bpol > 1e10:
            xfault_newref = topref[0]
            #print('ok')
            yfault_newref = amod2*(xfault_newref)*(xfault_newref-amod1)*(xfault_newref-2)

        else:
            #print(model)
            #pdb.set_trace()
            polsolve = np.zeros(4)
            polsolve[0] = amod2
            polsolve[1] = -(2+amod1)*amod2
            polsolve[2] = (amod1*amod2*2- Apol)
            polsolve[3] = -Bpol
            solx = np.roots(polsolve)#only return real number
            #print(solx)
            ind = np.where((solx>0) & (solx< 2) & (solx.imag == 0))
            indreal = ind[0].astype('int') # because index is int
            #print(indreal)
            #if indreal.size > 0:
            #xfault_newref = np.zeros(indreal.size,0)
            xfault_newref = np.full_like(indreal,0).astype('float') #because coord is float
            for k in range(indreal.size):
                xfault_newref[k] = solx[indreal[k]].real
            #if indreal.size >0:
            #    indimag = np.where(imag(solx) ==0)
            #    indimag = indimag[0][0]
            #    xfault_newref = float(solx[indimag].real)
            #print(xfault_newref)
            xfault_newref   = min(xfault_newref)
            yfault_newref   = Apol*xfault_newref + Bpol
        xyfault_newref    = np.zeros(2)
        xyfault_newref[0] = xfault_newref
        xyfault_newref[1] = yfault_newref
        fault_new = reversefindpoint(p1,p2,xyfault_newref)
        xfault_new = fault_new[0].real
        yfault_new = fault_new[1].real

        botfaultx[i] = xfault_new
        botfaulty[i] = yfault_new
        diffx[i] = bottom[0] - xfault_new
        diffy[i] = bottom[1] - yfault_new

    #modified,2021/11/15
    #for i in range(1,disct_x+1):
    for i in range(1,disct_x):
        if i == disct_x:
            for j in range(1,disct_z+1):
                #pdb.set_trace()
                if j == disct_z:
                    xfault_s[j,i] = xfault_s[j,i]- 0.8*diffx[i-1]* (j-1)/(disct_z-1)
                    yfault_s[j,i] = yfault_s[j,i]- 0.8*diffy[i-1]* (j-1)/(disct_z-1)
                else:
                    xfault_s[j,i] = xfault_s[j,i]- diffx[i-1]* (j-1)/(disct_z-1)
                    yfault_s[j,i] = yfault_s[j,i]- diffy[i-1]* (j-1)/(disct_z-1)
        else:
            xfault_s[-1,i] = botfaultx[i]
            yfault_s[-1,i] = botfaulty[i]
            for j in range(1,disct_z):
                xfault_s[j,i] = xfault_s[j,i]- diffx[i]* (j-1)/(disct_z-1)
                yfault_s[j,i] = yfault_s[j,i]- diffy[i]* (j-1)/(disct_z-1)
    
    ang1_s=np.zeros(disct_z-1)
    j=0
    for i in range(1,disct_z):
        zdiff = abs(np.mean(zfault[i+1,:]) - np.mean(zfault[i,:]))
        xdiff = abs(np.mean(xfault[i+1,:]) - np.mean(xfault[i,:]))
        theta = np.arctan(zdiff/xdiff)*180/math.pi
        diffall = np.sqrt(diffx**2+diffy**2)

        if (theta > 40) or (max(diffall)>50):
            ang1_s[j] = 0
        else:
            ang1_s[j] = 1
        j = j + 1
    #print(ang1)

    c = np.where(ang1_s==0)

    if np.size(c) >0:
        ang_s = 0
    else:
        ang_s = 1

    #print(np.where(ang1==0))
    #print(len(np.where(ang1==0)))
    #pdb.set_trace()
    p_s = (xfault_s.T).reshape(-1,1)
    q_s = (yfault_s.T).reshape(-1,1)
    r_s = (zfault_s.T).reshape(-1,1)
    #pdb.set_trace()

    rowp = xfault_s.shape[0]
    colp = yfault_s.shape[1]

    numpatch = 2*((rowp-1)*(colp-1))
    #pdb.set_trace()

    trired_s = np.zeros(numpatch*3).reshape(numpatch,3)
    k = 0
    #trired = []
    for i in range(0,colp-1):
        for j in range(0,rowp-1):

            trired_s[k,:]   = np.array([i*rowp+j, i*rowp+j+1, (i+1)*rowp+j+1])

            trired_s[k+1,:] = np.array([i*rowp+j, (i+1)*rowp+j+1, (i+1)*rowp+j])

            k = k +2
    return p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s


# def makemesh_Nepal_Himalaya(maxdep,model_angle,model_depth,model_strike,surftrace,disct_z):
#     #02/04/2024 by Guoguang
#     #The down-dip variation is modeled by a few piecewise segments

#     #Input parameters:
#     #maxdep, max depth for faults (km)
#     #model_angle:  [angle1 angle2 angle3 angle4]
#     #model_depth:  [depth1 depth2 depth3]
#     #model_strike: [amod1 amod2]
    
#     #% as maxdep = depth1+depth2+depth3+depth4, the depth w.r.t segment4 is
#     #given by depth4 = maxdep - (depth1+depth2+depth3)

#     #surftrace,N*3(x,y,z) arrays for surface traces
#     #disct_z,number of patchs along dip

#     #Return parameters:
#     #p,q,r,trired,ang,xfault,yfault,zfault

#     import numpy as np
#     from scipy import integrate
#     from scipy.optimize import least_squares as lsq
#     from math import radians,cos,sin,tan
#     import math
#     import pdb
#     import time

#     # a = model[0]/100
#     # b = model[1]/100
#     amod1 = model_strike[0]
#     amod2 = model_strike[1]/10


#     xdata = surftrace[:,0]
#     ydata = surftrace[:,1]
#     zsurf = surftrace[:,2]

#     num_x =  xdata.shape[0]
#     strike = np.zeros(num_x)
#     #strikes for started and ended points are preferentially determined
#     strike[0] = 90 - np.arctan((ydata[1]-ydata[0])/(xdata[1]-xdata[0]))*180/math.pi
#     strike[num_x-1] = 90 - np.arctan((ydata[num_x-1]-ydata[num_x-2])/(xdata[num_x-1]-xdata[num_x-2]))*180/math.pi
#     for i in range(1,num_x-1):
#         strike1 = 90 - np.arctan((ydata[i]-ydata[i-1])/(xdata[i]-xdata[i-1]))*180/math.pi
#         strike2 = 90 - np.arctan((ydata[i+1]-ydata[i])/(xdata[i+1]-xdata[i]))*180/math.pi
#         strike[i] = 0.5*(strike1 + strike2)
#     stri = np.mean(strike)

#     #define the piecewise function
#     #frist,clear about dip angle and depth of each segment
#     depth_final_segment = maxdep - sum(model_depth); # the depth of fininal segment needs to be determined
#     model_depth_all = model_depth.append(depth_final_segment)
    
#     #calculate the distance along profile and z coordinate (negative) of endpoints on the 2-D profile
#     Distance_et,z_et = cal_endpoint_coordinate(model_angle,model_depth_all)
#     net = z_et.size
#     #we will parameterize the fault in Cartesian system
#     #we need calculate x and y components of Distance depending on different strikes
#     # x_et = Distance_et*cos(radians(180 - strike))
#     # y_et = Distance_et*sin(radians(180 -strike))
#     x_et = Distance_et*cos(radians(180 - str))

#     # model the first profile from the frist point at the strike direction
#     # It aims to solve how to divide z according to number disct_z, since all
#     # all profiles actually share the same dividing of z


#     for i in range(0,1):
#             xi1 = xdata[i]
#             zi1 = zsurf[0]
#             zi2 = -maxdep
            
#             d,fulllen = piecewise_fun(z_et,Distance_et,z_et[net-1])
#             seglen = abs(fulllen/disct_z)#divide into disct_z pieces along dip

#             zinc = np.zeros(disct_z+1)
#             zinc[0] = zi1

#             xi1_ = x_et[0]
#             c = xi1 - xi1_ #offsets
            
#             xinc = np.zeros(disct_z+1)
#             xinc[0] = xi1[0]

#             grid = range(zi1,zi2,-0.01)
#             if grid[-1] != zi2:
#                 grid = np.append(grid.zi2)
            
#             len_grd =[]
#             for j in range(len(grid)):
#                 d_,len, = piecewise_fun(z_et,Distance_et,grid[j])
            

#             #pdb.set_trace()
#             for kl in range(0,disct_z):
#                 if kl == 0:
#                     func = integrate.quad(integrad,0,zi1)[0] -seglen
#                 else:
#                     func = length(zinc[kl])[0]-seglen
#                 F = lambda z:length(z)[0]-func
#                 zinc[kl+1] = lsq(F,-10,method='lm')['x']
#                 xinc = a*zinc**2+b*zinc+c
#                 #print(xinc)
#                 #pdb.set_trace()
    
#     # number of patchs along strike 
#     disct_x = num_x -1
#     # to save rectangle vertex
#     xfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
#     yfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
#     zfault = np.zeros((disct_x+1)*(disct_z+1)).reshape(disct_z+1,disct_x+1)
#     for i in range(0,disct_x+1):
#         x_surf = xdata[i]
#         y_surf = ydata[i]
#         if i == 0:
#             pol = np.array([a,b,c])
#         else:
#             pd = x_surf - xdata[0]
#             pol = np.array([a,b,c])
#             pol[2]=pol[2]+pd
#         xinc = np.polyval(pol,zinc)
#         xinc[0] = x_surf
#         # stri = np.mean(strike)
#         #direction of the polynomial curve
#         dirn = stri + 90
#         if dirn > 0 and dirn <= 90:
#             dirn = 90 - dirn
#         elif dirn > 90 and dirn <= 270:
#             dirn = -(dirn - 90)
#         elif dirn >270 and dirn <= 360:
#             dirn = 180- (dirn- 270)
#         yinc = np.zeros(len(xinc))
#         yinc[0] = y_surf
#         for j in range(1,len(xinc)):
#             yinc[j] = np.tan(dirn*math.pi/180)*(xinc[j]-xinc[0]) + yinc[0]
#         xfault[:,i] = xinc
#         yfault[:,i] = yinc
#         zfault[:,i] = zinc
#     p1 = np.array([xfault[-1, 0], yfault[-1, 0]])
#     p2 = np.array([xfault[-1,-1], yfault[-1,-1]])

#     p1ref = findpoint(p1,p2,p1)# coordinate transform
#     p2ref = findpoint(p1,p2,p2)
    
#     #------amod1 and amod2 conrol curve------
#     diffx = np.zeros(disct_x)
#     diffy = np.zeros(disct_x)
#     botfaultx = np.zeros(disct_x)
#     botfaulty = np.zeros(disct_x)
#     #pdb.set_trace()
#     for i in range(1,disct_x):
#         top = np.zeros(2)
#         bottom = np.zeros(2)
#         top[0] = xfault[0,i]
#         top[1] = yfault[0,i]
#         bottom[0] = xfault[-1,i]
#         bottom[1] = yfault[-1,i]

#         topref    = findpoint(p1,p2,top)
#         bottomref = findpoint(p1,p2,bottom)
#         #pdb.set_trace()
#         Apol = (topref[1] - bottomref[1])/(topref[0]-bottomref[0])
#         Bpol  = topref[1] - Apol*topref[0]
#         #print(Apol)
#         #along strike is just as a line,our line is perpendicular to the strike  
#         if Apol == float('inf') or Bpol == float('inf') or Apol > 1e10 or Bpol > 1e10 or np.isnan(Apol):
#             xfault_newref = topref[0]
#             #print('ok')
#             yfault_newref = amod2*(xfault_newref)*(xfault_newref-amod1)*(xfault_newref-2)
#         else:
#             #print(model)
#             #pdb.set_trace()
#             polsolve = np.zeros(4)
#             polsolve[0] = amod2
#             polsolve[1] = -(2+amod1)*amod2
#             polsolve[2] = (amod1*amod2*2- Apol)
#             polsolve[3] = -Bpol
#             solx = np.roots(polsolve)#only return real number
#             #print(solx)
#             ind = np.where((solx>0) & (solx< 2) & (solx.imag == 0))
#             indreal = ind[0].astype('int') # because index is int
#             #print(indreal)
#             #if indreal.size > 0:
#             #xfault_newref = np.zeros(indreal.size,0)
#             xfault_newref = np.full_like(indreal,0).astype('float') #because coord is float
#             for k in range(indreal.size):
#                 xfault_newref[k] = solx[indreal[k]].real
#             #if indreal.size >0:
#             #    indimag = np.where(imag(solx) ==0)
#             #    indimag = indimag[0][0]
#             #    xfault_newref = float(solx[indimag].real)
#             #print(xfault_newref)
#             xfault_newref   = min(xfault_newref)
#             yfault_newref   = Apol*xfault_newref + Bpol
#         xyfault_newref    = np.zeros(2)
#         xyfault_newref[0] = xfault_newref
#         xyfault_newref[1] = yfault_newref
#         fault_new = reversefindpoint(p1,p2,xyfault_newref)
#         xfault_new = fault_new[0].real
#         yfault_new = fault_new[1].real

#         botfaultx[i] = xfault_new
#         botfaulty[i] = yfault_new
#         diffx[i] = bottom[0] - xfault_new
#         diffy[i] = bottom[1] - yfault_new
#     #modified,2021/11/05
#     #for i in range(1,disct_x+1):
#     for i in range(1,disct_x):
#         if i == disct_x:
#             for j in range(1,disct_z+1):
#                 #pdb.set_trace()
#                 if j == disct_z:
#                     xfault[j,i] = xfault[j,i]- 0.8*diffx[i-1]* (j-1)/(disct_z-1)
#                     yfault[j,i] = yfault[j,i]- 0.8*diffy[i-1]* (j-1)/(disct_z-1)
#                 else:
#                     xfault[j,i] = xfault[j,i]- diffx[i-1]* (j-1)/(disct_z-1)
#                     yfault[j,i] = yfault[j,i]- diffy[i-1]* (j-1)/(disct_z-1)
#         else:
#             xfault[-1,i] = botfaultx[i]
#             yfault[-1,i] = botfaulty[i]
#             #for j in range(1,disct_z):
#             #    xfault[j,i] = xfault[j,i]- diffx[i]* (j-1)/(disct_z-1)
#             #    yfault[j,i] = yfault[j,i]- diffy[i]* (j-1)/(disct_z-1)
#             # modified , 2021/12/26
#             for j in range(0,disct_z):
#                 xfault[j,i] = xfault[j,i]- diffx[i]* (j)/(disct_z)
#                 yfault[j,i] = yfault[j,i]- diffy[i]* (j)/(disct_z)

#     ang1=np.zeros(disct_z-1)
#     j=0
#     for i in range(1,disct_z):
#         zdiff = abs(np.mean(zfault[i+1,:]) - np.mean(zfault[i,:]))
#         xdiff = abs(np.mean(xfault[i+1,:]) - np.mean(xfault[i,:]))
#         theta = np.arctan(zdiff/xdiff)*180/math.pi
#         diffall = np.sqrt(diffx**2+diffy**2)

#         if (theta > 40) or (max(diffall)>50):
#             ang1[j] = 0
#         else:
#             ang1[j] = 1
#         j = j + 1
#     #print(ang1)

#     c = np.where(ang1==0)

#     if np.size(c) >0:
#         ang = 0
#     else:
#         ang = 1

#     #print(np.where(ang1==0))
#     #print(len(np.where(ang1==0)))
#     p = (xfault.T).reshape(-1,1)
#     q = (yfault.T).reshape(-1,1)
#     r = (zfault.T).reshape(-1,1)
#     #pdb.set_trace()

#     rowp = xfault.shape[0]
#     colp = yfault.shape[1]

#     numpatch = 2*((rowp-1)*(colp-1))
#     #pdb.set_trace()

#     trired = np.zeros(numpatch*3).reshape(numpatch,3)
#     k = 0
#     #trired = []
#     for i in range(0,colp-1):
#         for j in range(0,rowp-1):

#             trired[k,:]   = np.array([i*rowp+j, i*rowp+j+1, (i+1)*rowp+j+1])

#             trired[k+1,:] = np.array([i*rowp+j, (i+1)*rowp+j+1, (i+1)*rowp+j])

#             k = k +2
#     #print(trired)
#     #print(trired.shape)

#     return p,q,r,trired,ang,xfault,yfault,zfault



def makemesh_Nepal_Himalaya(maxdep, model_angle, model_depth, model_strike, surftrace, disct_z):
    #02/04/2024 by Guoguang
    #The down-dip variation is modeled by a few piecewise segments

    #Input parameters:
    #maxdep, max depth for faults (km)
    #model_angle:  [angle1 angle2 angle3 angle4]
    #model_depth:  [depth1 depth2 depth3]
    #model_strike: [amod1 amod2]
    
    #% as maxdep = depth1+depth2+depth3+depth4, the depth w.r.t segment4 is
    #given by depth4 = maxdep - (depth1+depth2+depth3)

    #surftrace,N*3(x,y,z) arrays for surface traces
    #disct_z,number of patchs along dip

    #Return parameters:
    #p,q,r,trired,ang,xfault,yfault,zfault

    import numpy as np

    amod1 = model_strike[0]  # point solution
    amod2 = model_strike[1] / 10  # scale

    xdata = surftrace[:, 0]
    ydata = surftrace[:, 1]
    zsurf = surftrace[:, 2]

    num_x = xdata.size
    strike = np.zeros(num_x)
    strike[0] = 90 - np.degrees(np.arctan2(ydata[1] - ydata[0], xdata[1] - xdata[0]))
    strike[-1] = 90 - np.degrees(np.arctan2(ydata[-1] - ydata[-2], xdata[-1] - xdata[-2]))
    for i in range(1, num_x - 1):
        strike1 = 90 - np.degrees(np.arctan2(ydata[i] - ydata[i - 1], xdata[i] - xdata[i - 1]))
        strike2 = 90 - np.degrees(np.arctan2(ydata[i + 1] - ydata[i], xdata[i + 1] - xdata[i]))
        strike[i] = 0.5 * (strike1 + strike2)
    str_ = np.mean(strike)

    xfault = []
    yfault = []
    zfault = []

    depth_final_segment = maxdep - np.sum(model_depth)
    model_depth_all = np.append(model_depth, depth_final_segment)

    Distance_et, z_et = cal_endpoint_coordinate(model_angle, model_depth_all)
    net = len(z_et)
    x_et = Distance_et * np.cos(np.radians(180 - str_))

    for _ in range(1):
        xi1 = xdata[0]
        zi1 = zsurf[0]
        zi2 = -maxdep

        d, fulllen = piecewise_fun(z_et, Distance_et, z_et[-1])
        seglen = abs(fulllen / disct_z)

        zinc = np.zeros(disct_z + 1)
        zinc[0] = zi1

        xi1_ = x_et[0]
        c = xi1 - xi1_
        xinc = np.zeros(disct_z + 1)
        xinc[0] = xi1

        grid = np.arange(zi1, zi2 - 0.01, -0.01)
        
        if grid[-1] != zi2:
            grid = np.append(grid, zi2)
        numg = len(grid)
        len_grd = np.zeros(numg)
        for j in range(numg):
            len_grd[j], _ = piecewise_fun(z_et, Distance_et, grid[j])

        for kl in range(1, disct_z + 1):
            len_need = kl * seglen
            diff = np.abs(len_grd - len_need)
            minIndex = np.argmin(diff)

            zinc[kl] = grid[minIndex]

            x_, _ = piecewise_fun(z_et, x_et, zinc[kl])
            xinc[kl] = x_ + c

    disct_x = num_x - 1
    for i in range(disct_x + 1):
        x_surf = xdata[i]
        y_surf = ydata[i]

        pd = x_surf - xdata[0]
        xinc_ = xinc + pd

        dirn = str_ + 90
        if 0 < dirn <= 90:
            dirn = 90 - dirn
        elif 90 < dirn <= 270:
            dirn = -(dirn - 90)
        elif 270 < dirn <= 360:
            dirn = 180 - (dirn - 270)
        yinc = np.zeros(len(xinc_))
        yinc[0] = y_surf

        for j in range(1, len(xinc_)):
            yinc[j] = np.tan(np.radians(dirn)) * (xinc_[j] - xinc_[0]) + yinc[0]
        xfault.append(xinc_)
        yfault.append(yinc)
        zfault.append(zinc)

    xfault = np.array(xfault)
    yfault = np.array(yfault)
    zfault = np.array(zfault)

    p1 = np.array([xfault[-1, 0], yfault[-1, 0]])
    p2 = np.array([xfault[-1, -1], yfault[-1, -1]])
    p1ref = findpoint(p1, p2, p1)
    p2ref = findpoint(p1, p2, p2)

    diffx = np.zeros(disct_x)
    diffy = np.zeros(disct_x)
    botfaultx = np.zeros(disct_x)
    botfaulty = np.zeros(disct_x)
    for i in range(1, disct_x):
        top = np.array([xfault[0, i], yfault[0, i]])
        bottom = np.array([xfault[-1, i], yfault[-1, i]])

        topref = findpoint(p1, p2, top)
        bottomref = findpoint(p1, p2, bottom)

        Apol = (topref[1] - bottomref[1]) / (topref[0] - bottomref[0])
        Bpol = topref[1] - Apol * topref[0]

        if Apol == np.inf or Bpol == np.inf or Apol > 1e10 or Bpol > 1e10 or topref[0] == bottomref[0]:
            xfault_newref = topref[0]
            yfault_newref = amod2 * xfault_newref * (xfault_newref - amod1) * (xfault_newref - 2)
        else:
            polsolve = [amod2, -(2 + amod1) * amod2, (amod1 * amod2 * 2 - Apol), -Bpol]
            solx = np.roots(polsolve)
            indreal = np.where((solx > 0) & (solx < 2) & (np.isreal(solx)))[0]
            xfault_newref = np.min(solx[indreal])
            yfault_newref = Apol * xfault_newref + Bpol

        fault_new = reversefindpoint(p1, p2, [xfault_newref, yfault_newref])
        xfault_new = np.real(fault_new[0])
        yfault_new = np.real(fault_new[1])

        botfaultx[i] = xfault_new
        botfaulty[i] = yfault_new
        diffx[i] = bottom[0] - xfault_new
        diffy[i] = bottom[1] - yfault_new

    for i in range(1, disct_x):
        if i == disct_x:
            for j in range(disct_z + 1):
                xfault[j, i] -= diffx[i - 1] * (j - 1) / disct_z
                yfault[j, i] -= diffy[i - 1] * (j - 1) / disct_z
        else:
            xfault[-1, i] = botfaultx[i]
            yfault[-1, i] = botfaulty[i]
            for j in range(disct_z):
                xfault[j, i] -= diffx[i] * (j - 1) / disct_z
                yfault[j, i] -= diffy[i] * (j - 1) / disct_z

    ang1 = []
    for i in range(1, disct_z):
        zdiff = np.abs(np.mean(zfault[i + 1, :]) - np.mean(zfault[i, :]))
        xdiff = np.abs(np.mean(xfault[i + 1, :]) - np.mean(xfault[i, :]))
        theta = np.degrees(np.arctan(zdiff / xdiff))
        diffall = np.sqrt(diffx**2 + diffy**2)
        if theta > 40 or np.max(diffall) > 50:
            ang1.append(0)
        else:
            ang1.append(1)

    if np.sum(ang1) > 0:
        ang = 0
    else:
        ang = 1

    p = xfault.flatten()
    q = yfault.flatten()
    r = zfault.flatten()

    rowp = xfault.shape[0]
    colp = xfault.shape[1]
    trired = np.empty((0, 3), dtype=int)
    for i in range(colp - 1):
        for j in range(rowp - 1):
            trired = np.vstack((trired, [(i - 1) * rowp + j, (i - 1) * rowp + j + 1, i * rowp + j + 1]))
            trired = np.vstack((trired, [(i - 1) * rowp + j, i * rowp + j + 1, i * rowp + j]))
    return p, q, r, trired, ang, xfault, yfault, zfault





def piecewise_fun(z_point,x_point,z):
    '''
    %02/04/2024 by Guoguang
    %construct a piecewise function based on the given endpoint

    %Input:
    %(z_point,x_point) on the 2D plane 
    %x_point is postive, y_point is nagative

    %Output:
    %return the corresponding value y for the input variable x.
    %reture the line length(len) between the first point of x_point and the input variabl x.
    %note! the input x should be between the minimum and maximum of x_point.   
    '''
    
    num_z = z_point.size
    num_x = x_point.size
    len = 0

    if num_z != num_x:
        print('endpoint are wrong')
        x = None
        return x,len
    else:
        if z <= z_point[0] and z>=z_point[num_z-1]:
            for i in range(0,num_z):
                #two endpoints
                z1 = z_point[i]
                z2 = z_point[i+1]

                x1 = x_point[i]
                x2 = x_point[i+1]

                if z<=z1 and z>=z2:
                    #slope of a line
                    k = (x2-x1)/(z2-z1)
                    x = k*(z-z1) + x1

                    seglen = ((z-z1)**2+(x-x1)**2)**0.5
                    len = seglen + len
                elif z<z2:
                    seglen = ((z2-z1)**2 + (x2-x1)**2)**0.5
                    len = seglen + len
        else:
            x = None
    return x,len

def cal_endpoint_coordinate(angle,depth):
    '''
    % 02/04/2024
    % all segments are connected 
    % we calculate coordinates of endpoints  for these segments

    %Input:
    % angle (degree) = [seg1_ang,seg2_ang,...,segn_ang], dip angles of segments
    % depth (degree)= [seg1_dep,seg2_dep,...,segn_dep], depth ranges of segments

    % Output:
    % x, the coordinate along profile, positive
    % y, the coordinate along depth,   negative

    %reference point is x0 = (0,0)
    '''
    from math import radians,tan

    num_a = angle.size
    num_d = angle.depth
    
    x0 = 0
    y0 = 0

    x_ = x0
    y_ = y0

    x = []
    y = []
    x.append(x_)
    y.append(y_)

    if num_a != num_d:
        print('the input data dimension are wrong')
        x = None
        y = None
        return x,y
    else:
        for i in range(0,num_a):
            seg_ang = angle[i]
            seg_dep = depth[i]

            dx = seg_dep/tan(radians(seg_ang))
            dy = seg_dep

            x_  = x_ + dx
            y_  = y_ - dy

            x.append(x_)
            y.append(y_)
    return x,y 







'''
make a posterior of model
'''

def posterior(model,others):
    import syn
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    
    disct_x = others[0]         #disct_x
    disct_z = others[1]         #disct_z
    disp1   = others[2]         #disp1
    plot1   = others[3]         #plot1
    weight  = others[4]         #weight
    LB      = others[5]         #LB
    UB      = others[6]         #UB
    obsdata = others[7]         #obsdata
    subdisp = others[8]         #subdisp
    subloc  = others[9]         #subloc
    surface = others[10]        #surface
    Cd      = others[11]        #Cov  matrix

    numdata = subdisp.size #观测数据个数
    #model = model.reshape(1,len(model))#模型值向量（slip hyperparameter geometry)
    #t = np.where(model <=UB and model >= LB) #输入值需要在上限和下限之内  
    #t1 = np.where(model <= UB)
    #t2 = np.where(model >= LB)
 
    #if t1[1].size != model.size:
    #    return
    #if t2[1].size != model.size:
    #    return
    
    


    '''
    #make the triangular element for the fault
    '''
    model1 = model[0:5]#this is geometry parameters
    p,q,r,trired,ang,xfault,yfault,zfault = makemesh(model1,surface,disct_x,disct_z)
    '''
    #set the slip values
    '''
    numpar = trired.shape[0]#number of TDEs
    #pdb.set_trace()
    slipall = model[7:]
    dipslip = slipall[0:numpar]#this is slip of dip
    #calculate the moment magnitude
    momentmag = calc_moment(trired,p,q,r,slipall)
    #print(momentmag)
    if momentmag < 6.7 or momentmag > 7.3:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf
    '''
    #define the hyperparameters
    '''
    sigmasq = 10**model[5]#convert log into actual value
    rhosq   = 10**model[6]
    betasq = sigmasq/rhosq
    
    '''
    #calculate the slip prior probability
    '''

    model3 = np.hstack((model[0:5].reshape(1,5),rhosq.reshape(1,1)))
    #pdb.set_trace()
    obfnslip,reslaplac,ltl = slipprior(model3,trired,p,q,r,dipslip)
    
    #smooth is too much
    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf
   
    '''
    #calculate the likelihood function
    '''
    # Calculate greens function
    greens,obsdata = syn.grn_func(subloc,subdisp,trired,p,q,r)
    
    model4 = dipslip
    
    #convert covariance of observation to weight
    inv_cov = np.full_like(Cd,0)
    for i in range(0,Cd.shape[0]):
        inv_cov[i,i] = 1/Cd[i,i]
    
    #pdb.set_trace()
    
    objfnllikeli,resdata = likelinew(model4,greens,obsdata,sigmasq,inv_cov)
    '''
    give log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        #invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
        invltlval = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        logfinal =  -9e15
    else:
        datanumval = 2*numdata
        first_part = -numpar/2*np.log10(rhosq)-numdata/2*np.log10(sigmasq) + invltlval + datanumval
        second_part = -(1/(2*sigmasq))*(objfnllikeli + betasq*obfnslip)/(np.log10(math.exp(1)))
        logfinal = first_part +  second_part 
   

    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)    
    return pdf
def posterior_GPS(model,others):
    #this suitable when only one fault, using GPS data
    from syn import grn_func_GPS
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb

    disct_z   = others[0]         #disct_z
    surftrace = others[1]         #surftrace
    maxdep    = others[2]         #
    Mw        = others[3]         #
    rake      = others[4]
    
    GPScoord1  = others[5]         #GPScoord
    GPSdata1   = others[6]         #GPSdata

    GPScoord2 = others[7]
    GPSdata2 = others[8]
    
    weight_matrix = others[9]         #weight matrix

    '''
    #make the triangular element for the fault
    '''
    model1 = model[0:4]#D1 D2 S1 S2
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model1,surftrace,disct_z)
    #pdb.set_trace() 
    '''
    #get the slip values
    '''
    numpar = trired.shape[0]#number of TDEs

    slip =  model[7:2*numpar+7]
    slip_para = slip[0:numpar]#slip component parallel the main rake
    slip_perp = slip[numpar:numpar*2]#slip component perpendicular the main rake

    #calculate the moment magnitude
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    
    momentmag = calc_moment(trired,p,q,r,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-1 or momentmag > Mw+1:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf   

    '''
    #get the hyper parameters: scale factor 1, scale factor 2, smooth parameter
    '''
    sigma1 = 10**model[4]#convert log into actual value
    sigma2 = 10**model[5]#smooth parameter

    #if we want to apply Gauss prior for the perpendcular slips
    #we need add a parameter to scale variance.
    rhosq = 10**model[6]

    '''
    #calculate the slip prior probability,laplacian regularity
    '''

    # pdb.set_trace()  # disabled for the public release
    obfnslip,ltl = slipprior(trired,p,q,r,slip)

    #smooth is not ok
    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf
    '''
    #calculate the likelihood function of obs data
    '''
    # Calculate greens function,data 1
    grn1,datavec1 = grn_func_GPS(GPScoord1,GPSdata1,trired,p,q,r,rake)
    # if NaN exists
    index = np.where(np.isnan(grn1))
    grn1[index] == 0
    
    numdata1 = datavec1.size # number for data, 3*GPS_station_num
    #pdb.set_trace()
    objfnllikeli1,resdata1 = likelinew_GPS(slip,grn1,datavec1,weight_matrix)
    
    # Calculate greens function,data 2
    grn2,datavec2 = grn_func_GPS(GPScoord2,GPSdata2,trired,p,q,r,rake)
        # if NaN exists
    index = np.where(np.isnan(grn2))
    grn2[index] == 0

    numdata2 = datavec2.size # number for data, 3*GPS_station_num
    #pdb.set_trace()
    objfnllikeli2,resdata2 = likelinew_GPS(slip,grn2,datavec2,weight_matrix)



    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        #invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
        invltlval = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        logfinal =  -9e15
    else:

        #for GPS data likehood
        datanumval1 = 2*numdata1
        datanumval2 = 2*numdata2
        A1 = -numdata1/2*np.log10(sigma1) + datanumval1 - (1/(2*sigma1))*objfnllikeli1*(np.log10(math.exp(1)))
        A2 = -numdata2/2*np.log10(sigma2) + datanumval2 - (1/(2*sigma2))*objfnllikeli2*(np.log10(math.exp(1)))
        
        #for prior comsttrains,using laplacian regularity,for slip_para, and also slip_perp
        B1 = -(numpar*2)/2*np.log10(rhosq) + invltlval - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1)))
        #for prior constrains,using Gauss distribution,only for slip_perp, numpar slips
        #B2 = -numpar/2*np.log10(sigma2) + 1 - (1/(2*sigma2))*(np.sum(slip_perp*slip_perp))*(np.log10(math.exp(1)))
        #
        logfinal = A1  + A2  + B1

    if np.isnan(logfinal):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf




def posterior_InSAR(model,others):
    #this is suitable when only one fault
    
    from syn import grn_func_InSAR
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np 
    import pdb
    #pdb.set_trace()
    
    disct_z   = others[0]         #disct_z
    surftrace = others[1]         #surftrace
    maxdep    = others[2]         #
    Mw        = others[3]         #
    rake      = others[4] 
    InSARasc  = others[5]         #InSARasc
    InSARdec  = others[6]         #InSARdec
    inv_cov_asc    = others[7]         #Cov  matrix
    inv_cov_dec    = others[8]         #Cov  matrix
    
    '''
    #make the triangular element for the fault
    '''
    model1 = model[0:4]#D1 D2 S1 S2
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model1,surftrace,disct_z) 
    
    '''
    #get the slip values
    '''
    numpar = trired.shape[0]#number of TDEs

    slip =  model[7:2*numpar+7]
    slip_para = slip[0:numpar]#slip component parallel the main rake
    slip_perp = slip[numpar:numpar*2]#slip component perpendicular the main rake

    #calculate the moment magnitude
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    momentmag = calc_moment(trired,p,q,r,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-0.3 or momentmag > Mw+0.3:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf

    '''
    #get the hyper parameters: scale factor 1, scale factor 2, smooth parameter
    '''
    sigma1  = 10**model[4]#convert log into actual value
    sigma2  = 10**model[5]#convert log into actual value
    rhosq   = 10**model[6]#smooth parameter
    
    

    '''
    #calculate the slip prior probability,laplacian regularity
    '''

    #pdb.set_trace()
    obfnslip,reslaplac,ltl = slipprior(trired,p,q,r,slip)

    #smooth is not ok
    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf

    '''
    #calculate the likelihood function of obs data
    '''
    # Calculate greens function


    #Ascend data
    InSARcoord1 = InSARasc[:,0:3]
    InSARvec1   = InSARasc[:,3:6]
    InSARlos1   = InSARasc[:,6]

    grn1,datavec1 = grn_func_InSAR(InSARcoord1,InSARlos1,trired,p,q,r,rake,InSARvec1)

    #Descend data
    InSARcoord2 = InSARdec[:,0:3]
    InSARvec2   = InSARdec[:,3:6]
    InSARlos2   = InSARdec[:,6]

    grn2,datavec2 = grn_func_InSAR(InSARcoord2,InSARlos2,trired,p,q,r,rake,InSARvec2)
    
    grn = np.vstack((grn1,grn2))
    datavec = np.vstack((datavec1,datavec2))
    numdata1 = InSARlos1.size
    numdata2 = InSARlos2.size
    #convert covariance of observation to weight
    #inv_cov_asc = np.full_like(Cd_asc,0)
    #for i in range(0,Cd_asc.shape[0]):
    #    inv_cov_asc[i,i] = 1/Cd_asc[i,i]
    
    #inv_cov_dec = np.full_like(Cd_dec,0)
    #for i in range(0,Cd_dec.shape[0]):
    #    inv_cov_dec[i,i] = 1/Cd_dec[i,i]
   
    #pdb.set_trace()

    objfnllikeli1,resdata1 = likelinew(slip,grn1,InSARlos1,sigma1,inv_cov_asc)
    objfnllikeli2,resdata2 = likelinew(slip,grn2,InSARlos2,sigma2,inv_cov_dec)
  
    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        #invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
        invltlval = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        logfinal =  -9e15
    else:

        #for ascend data likehood
        datanumval1 = 2*numdata1
        A1 = -numdata1/2*np.log10(2*sigma1) + datanumval1 - (1/(2*sigma1))*objfnllikeli1*(np.log10(math.exp(1)))
        #for descend data likehood
        datanumval2 = 2*numdata2
        A2 = -numdata2/2*np.log10(2*sigma2) + datanumval2 - (1/(2*sigma2))*objfnllikeli2*(np.log10(math.exp(1)))
        #for prior comsttrains,using laplacian regularity
        B1 = -numpar/2*np.log10(rhosq)+invltlval - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1)))
       
        logfinal = A1 + A2 + B1

    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf


def posterior_ms_InSAR(model,others):
    #this is suitable when one is master fault and one is slave fault
    from syn import grn_func_InSAR
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb
    #pdb.set_trace()

    disct_z     = others[0]         #disct_z
    surftrace_m = others[1]         #surftrace
    surftrace_s = others[2]
    con_point   = others[3]
    maxdep      = others[4]         #
    Mw          = others[5]         #
    rake        = others[6]
    InSARasc    = others[7]         #InSARasc
    InSARdec    = others[8]         #InSARdec
    inv_cov_asc    = others[9]         #Cov  matrix
    inv_cov_dec    = others[10]        #Cov  matrix

    '''
    #make the triangular element for the fault
    '''
    model_m = model[0:4]#D1 D2 S1 S2
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model_m,surftrace_m,disct_z)
    model_s = model[4:6]#S1 S2
    p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_slavefault(model_s,surftrace_m,surftrace_s,disct_z,xfau,yfau,zfau,con_point)

    #get ensemble of two faults
    pnew = np.vstack((p,p_s))
    qnew = np.vstack((q,q_s))
    rnew = np.vstack((r,r_s))
    trirednew = np.vstack((trired,trired_s + p.shape[0]))

    #trirednew need be adjusted at connected point
    #con_point 1
    for i in range(0,disct_z+1):
        k = np.where(trirednew == i+p.shape[0])
        trirednew[k] = (disct_z+1)*(con_point -1)+i

    '''
    #get the slip values
    '''
    numpar = trirednew.shape[0]#number of TDEs
    #pdb.set_trace()
    slip =  model[10:2*numpar+10]#this is  modified as 10, because we introduce sigma3
    slip_para = slip[0:numpar]#slip component parallel the main rake
    slip_perp = slip[numpar:2*numpar]#slip component perpendicular the main rake

    #calculate the moment magnitude
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    momentmag = calc_moment(trirednew,pnew,qnew,rnew,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-0.3 or momentmag > Mw+0.3:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf

    '''
    #get the hyper parameters: scale factor 1, scale factor 2, smooth parameter
    '''
    sigma1  = 10**model[6]#convert log into actual value
    sigma2  = 10**model[7]#convert log into actual value
    rhosq   = 10**model[8]#smooth parameter
    
    #if we want to apply Gauss prior for the perpendcular slips
    #we need add a parameter to scale variance.
    sigma3 =  10**model[9]


    '''
    #calculate the slip prior probability,laplacian regularity
    '''

    #pdb.set_trace()
    obfnslip,reslaplac,ltl = slipprior(trirednew,pnew,qnew,rnew,slip)

    #smooth is not ok
    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf


    '''
    #calculate the likelihood function of obs data
    '''
    # Calculate greens function


    #Ascend data
    InSARcoord1 = InSARasc[:,0:3]
    InSARvec1   = InSARasc[:,3:6]
    InSARlos1   = InSARasc[:,6]

    grn1,datavec1 = grn_func_InSAR(InSARcoord1,InSARlos1,trirednew,pnew,qnew,rnew,rake,InSARvec1)

    #Descend data
    InSARcoord2 = InSARdec[:,0:3]
    InSARvec2   = InSARdec[:,3:6]
    InSARlos2   = InSARdec[:,6]

    grn2,datavec2 = grn_func_InSAR(InSARcoord2,InSARlos2,trirednew,pnew,qnew,rnew,rake,InSARvec2)
    
    k1      = np.where(np.isnan(grn1))
    grn1[k1] = 0


    k2      = np.where(np.isnan(grn2))
    grn2[k2] = 0

    grn = np.vstack((grn1,grn2))
    datavec = np.vstack((datavec1,datavec2))
    numdata1 = InSARlos1.size
    numdata2 = InSARlos2.size

    objfnllikeli1,resdata1 = likelinew(slip,grn1,InSARlos1,sigma1,inv_cov_asc)
    objfnllikeli2,resdata2 = likelinew(slip,grn2,InSARlos2,sigma2,inv_cov_dec)

    
    
    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        #invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
        invltlval = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        logfinal =  -9e15
    else:

        #for ascend data likehood
        datanumval1 = 2*numdata1
        A1 = -numdata1/2*np.log10(sigma1) + datanumval1 - (1/sigma1)*objfnllikeli1*(np.log10(math.exp(1)))
        #for descend data likehood
        datanumval2 = 2*numdata2
        A2 = -numdata2/2*np.log10(sigma2) + datanumval2 - (1/sigma2)*objfnllikeli2*(np.log10(math.exp(1)))
        #for prior constrains,using laplacian regularity,slip_para,slip_perp
        B1 = -numpar*2/2*np.log10(rhosq)+invltlval - (1/rhosq)*obfnslip*(np.log10(math.exp(1)))
        #for prior constrains,using Gauss distribution,only for slip_perp, numpar slips
        B2 = -numpar/2*np.log10(sigma3) + 1 - (1/sigma3)*((slip_perp.T).dot(slip_perp))*(np.log10(math.exp(1)))

        logfinal = A1 + A2 + B1 + B2

    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf



def posterior_mm_InSARlos_GPS(model,others):

    #this is suitable when one is master fault and one is master fault,that is two independent fault
    from syn import grn_func_InSAR
    from syn import grn_func_GPS
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb
    #pdb.set_trace()

    disct_z     = others[0]         #disct_z
    surftrace_m = others[1]         #surftrace
    surftrace_s = others[2]
    #con_point   = others[3]
    maxdep      = others[3]         #
    Mw          = others[4]         #
    rake        = others[5]

    InSARasc    = others[6]         #InSAR asc
    InSARdec    = others[7]         #InSAR dec
    weight_matrix_InSAR= others[8]         #Cov  matrix

    subloc      = others[9]         #GPSloc
    subdisp     = others[10]         #GPSdisp
    weight_matrix    = others[11]         #Cov  matrix
    
    grn1 = others[12]
    datavec1 = others[13]
    grn_g = others[14]
    datavec_g = others[15]
    pnew = others[16]
    qnew = others[17]
    rnew = others[18]
    trirednew = others[19]
    trired = others[20]
    trired_s = others[21]

    '''
    #make the triangular element for the fault
    '''
    model_m = model[0:4]#D1 D2 S1 S2
    #p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model_m,surftrace_m,disct_z)
    model_s = model[4:6]#D1 D2
    #p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_masterfault_onlydip(maxdep,model_s,surftrace_s,disct_z)

    #get ensemble of two faults
    #pnew = np.vstack((p,p_s))
    #qnew = np.vstack((q,q_s))
    #rnew = np.vstack((r,r_s))
    #trirednew = np.vstack((trired,trired_s + p.shape[0]))

    '''
    #get the slip values
    '''
    numpar = trirednew.shape[0]#number of total TDEs
    numpar1 = trired.shape[0]#number of TDEs for fault1
    numpar2 = trired_s.shape[0]#number of TDEs for fault2
    #pdb.set_trace()
    #total slip
    slip =  model[10:2*numpar+10]#this is  modified as 10, because we introduce sigma3
    slip_para = slip[0:numpar]#slip component parallel the main rake
    #fault1 
    slip_para1 = slip_para[0:numpar1]
    #fault2
    slip_para2 = slip_para[numpar1:numpar]

    slip_perp = slip[numpar:2*numpar]#slip component perpendicular the main rake
    #fault1
    slip_perp1 = slip_perp[0:numpar1]
    #fault2
    slip_perp2 = slip_perp[numpar1:numpar]

    #get slip for fault1 and fault2,respectively
    slip1 = np.vstack((slip_para1,slip_perp1))
    slip2 = np.vstack((slip_para2,slip_perp2))

    #calculate the moment magnitude
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    momentmag = calc_moment(trirednew,pnew,qnew,rnew,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-0.5 or momentmag > Mw+0.5:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf
    #pdb.set_trace()


    '''
    #get the hyper parameters: scale factor 1, scale factor 2, smooth parameter
    '''
    sigma1  = 10**model[6]#los data, InSAR,convert log into actual value
    sigma2  = 10**model[7]#3-D data, GPS, log into actual value
    sigma3  = 10**model[8]#prior for perp slip
    #rhosq1  = 10**model[7]#smooth parameter1
    #rhosq2  = 10**model[8]#
    rhosq  = 10**model[9]
    '''
    #calculate the slip prior probability,laplacian regularity
    '''

    #pdb.set_trace()
    #fault 1
    #obfnslip1,reslaplac1,ltl1 = slipprior(trired,p,q,r,slip1)
    #obfnslip2,reslaplac2,ltl2 = slipprior(trired_s,p_s,q_s,r_s,slip2)
    obfnslip,reslaplac,ltl = slipprior(trirednew,pnew,qnew,rnew,slip)
    #smooth is not ok
    #if obfnslip1 == float('inf') or obfnslip1 == float('-inf'):
    #    logfinal = -9e15
    #    pdf = np.float64(logfinal)
    #    return pdf
    #if obfnslip2 == float('inf') or obfnslip2 == float('-inf'):
    #    logfinal = -9e15
    #    pdf = np.float64(logfinal)
    #    return pdf

    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf

    '''
    #calculate the likelihood function of obs data
    '''
    # Calculate greens function, InSAR

    #Ascend data
    InSARcoord1 = InSARasc[:,0:3]
    InSARvec1   = InSARasc[:,3:6]
    InSARlos1   = InSARasc[:,6]
    #grn1,datavec1 = grn_func_InSAR(InSARcoord1,InSARlos1,trirednew,pnew,qnew,rnew,rake,InSARvec1)

    #Descend data
    #InSARcoord2 = InSARdec[:,0:3]
    #InSARvec2   = InSARdec[:,3:6]
    #InSARlos2   = InSARdec[:,6]
    #grn2,datavec2 = grn_func_InSAR(InSARcoord2,InSARlos2,trirednew,pnew,qnew,rnew,rake,InSARvec2)

    #grn_i = np.vstack((grn1,grn2))
    #datavec_i = np.vstack((datavec1,datavec2))
    grn_i = grn1
    datavec_i = datavec1
    # if NaN exists
    index      = np.where(np.isnan(grn_i))
    grn_i[index] = 0

    numdata_i = datavec_i.size # number for InSAR los data
    #pdb.set_trace()
    objfnllikeli_i,resdata_i = likelinew(slip,grn_i,datavec_i,weight_matrix_InSAR)
    
    
    # Calculate greens function, GPS
    #grn_g,datavec_g = grn_func_GPS(subloc,subdisp,trirednew,pnew,qnew,rnew,rake)
    # if NaN exists
    index = np.where(np.isnan(grn_g))
    grn_g[index] == 0
    #pdb.set_trace()
    numdata_g = datavec_g.size # number for data, 3*GPS_station_num
    #pdb.set_trace()
    objfnllikeli_g,resdata_g = likelinew_GPS(slip,grn_g,datavec_g,weight_matrix)

    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
        #invltlval1 = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl1))))
        #invltlval2 = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl2))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        logfinal =  -9e15
    else:

        #for InSAR los data likehood
        datanumval_i = 2*numdata_i
        A1 = -numdata_i/2*np.log10(sigma1) + datanumval_i - (1/(2*sigma1))*objfnllikeli_i*(np.log10(math.exp(1)))
        #A1 = -objfnllikeli_i*(np.log10(math.exp(1)))
        #for GPS data likehood
        datanumval_g = 2*numdata_g
        A2 = -numdata_g/2*np.log10(sigma2) + datanumval_g - (1/(2*sigma2))*objfnllikeli_g*(np.log10(math.exp(1)))
        #A2 = objfnllikeli_g*(np.log10(math.exp(1)))
        #for prior constrains,using laplacian regularity,slip_para,slip_perp(slip1),for fault 1
        #B1 = -numpar1*2/2*np.log10(rhosq1)+invltlval1 - (1/(2*rhosq1))*obfnslip1*(np.log10(math.exp(1)))
        #B2 = -numpar2*2/2*np.log10(rhosq2)+invltlval2 - (1/(2*rhosq2))*obfnslip2*(np.log10(math.exp(1)))
        B = -numpar/2*np.log10(rhosq)+invltlval - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1)))
        #B = -(1/(2*rhosq))*obfnslip*(np.log10(math.exp(1)))
        #for prior constrains,using Gauss distribution,only for slip_perp, numpar slips
        B2 = -numpar/2*np.log10(sigma3) + 1 - (1/sigma3)*((slip_perp.T).dot(slip_perp))*(np.log10(math.exp(1)))
        #B2 = -(slip_perp.T).dot(slip_perp)
        logfinal = A1 + A2 + B+B2

    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf

def posterior_mm_GPS(model,others):
    #this is suitable when one is master fault and one is master fault,that is two independent fault
    from syn import grn_func_InSAR
    from syn import grn_func_GPS
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb
    #pdb.set_trace()

    disct_z     = others[0]         #disct_z
    surftrace_m = others[1]         #surftrace
    surftrace_s = others[2]
    #con_point   = others[3]
    maxdep      = others[3]         #
    Mw          = others[4]         #
    rake        = others[5]
    subloc    = others[6]         #InSARasc
    subdisp    = others[7]         #InSARdec
    weight_matrix    = others[8]         #Cov  matrix
    
    grn = others[9]
    datavec = others[10]
    
    pnew = others[11]
    qnew = others[12]
    rnew = others[13]
    trirednew =  others[14]

    trired = others[15]
    trired_s = others[16]

    '''
    #make the triangular element for the fault
    '''
    model_m = model[0:4]#D1 D2 S1 S2
    #p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model_m,surftrace_m,disct_z)
    model_s = model[4:6]#D1 D2 S1 S2 
    #p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_masterfault_onlydip(maxdep,model_s,surftrace_s,disct_z)

    #get ensemble of two faults
    #pnew = np.vstack((p,p_s))
    #qnew = np.vstack((q,q_s))
    #rnew = np.vstack((r,r_s))
    #trirednew = np.vstack((trired,trired_s + p.shape[0]))

    '''
    #get the slip values
    '''
    numpar = trirednew.shape[0]#number of total TDEs
    numpar1 = trired.shape[0]#number of TDEs for fault1
    numpar2 = trired_s.shape[0]#number of TDEs for fault2
    #pdb.set_trace()
    #total slip
    slip =  model[8:2*numpar+8]#this is  modified as 10, because we introduce sigma3
    slip_para = slip[0:numpar]#slip component parallel the main rake
    #fault1 
    slip_para1 = slip_para[0:numpar1]
    #fault2
    slip_para2 = slip_para[numpar1:numpar]

    slip_perp = slip[numpar:2*numpar]#slip component perpendicular the main rake
    #fault1
    slip_perp1 = slip_perp[0:numpar1]
    #fault2
    slip_perp2 = slip_perp[numpar1:numpar]

    #get slip for fault1 and fault2,respectively
    slip1 = np.vstack((slip_para1,slip_perp1))
    slip2 = np.vstack((slip_para2,slip_perp2))

    #calculate the moment magnitude
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    momentmag = calc_moment(trirednew,pnew,qnew,rnew,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-0.5 or momentmag > Mw+0.5:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf
    #pdb.set_trace()
    '''
    #get the hyper parameters: scale factor 1, scale factor 2, smooth parameter
    '''
    sigma1  = 10**model[6]#3-D data, convert log into actual value
    #sigma2  = 10**model[9]#desend data, log into actual value
    #rhosq1  = 10**model[7]#smooth parameter1
    #rhosq2  = 10**model[8]#
    rhosq  = 10**model[7]

    '''
    #calculate the slip prior probability,laplacian regularity
    '''

    #pdb.set_trace()
    #fault 1
    #obfnslip1,reslaplac1,ltl1 = slipprior(trired,p,q,r,slip1)
    #obfnslip2,reslaplac2,ltl2 = slipprior(trired_s,p_s,q_s,r_s,slip2)
    obfnslip,reslaplac,ltl = slipprior(trirednew,pnew,qnew,rnew,slip)
    #smooth is not ok
    #if obfnslip1 == float('inf') or obfnslip1 == float('-inf'):
    #    logfinal = -9e15
    #    pdf = np.float64(logfinal)
    #    return pdf
    #if obfnslip2 == float('inf') or obfnslip2 == float('-inf'):
    #    logfinal = -9e15
    #    pdf = np.float64(logfinal)
    #    return pdf
    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf

    '''
    #calculate the likelihood function of obs data
    '''
    # Calculate greens function
    #grn,datavec = grn_func_GPS(subloc,subdisp,trirednew,pnew,qnew,rnew,rake)
    # if NaN exists
    #index = np.where(np.isnan(grn))
    #grn[index] == 0

    numdata = datavec.size # number for data, 3*GPS_station_num
    #pdb.set_trace()
    objfnllikeli,resdata = likelinew_GPS(slip,grn,datavec,weight_matrix)

    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
        #invltlval1 = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl1))))
        #invltlval2 = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl2))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        logfinal =  -9e15
    else:

        #for 3-D data likehood
        datanumval = 2*numdata
        A1 = -numdata/2*np.log10(sigma1) + datanumval - (1/(2*sigma1))*objfnllikeli*(np.log10(math.exp(1)))
        #A1 = -objfnllikeli*(np.log10(math.exp(1)))
        #for prior constrains,using laplacian regularity,slip_para,slip_perp(slip1),for fault 1
        #B1 = -numpar1*2/2*np.log10(rhosq1)+invltlval1 - (1/(2*rhosq1))*obfnslip1*(np.log10(math.exp(1)))
        #B2 = -numpar2*2/2*np.log10(rhosq2)+invltlval2 - (1/(2*rhosq2))*obfnslip2*(np.log10(math.exp(1)))
        B = -numpar/2*np.log10(rhosq)+invltlval - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1)))
        #B = - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1))) 
        #for prior constrains,using Gauss distribution,only for slip_perp, numpar slips
        #B2 = -numpar/2*np.log10(sigma3) + 1 - (1/sigma3)*((slip_perp.T).dot(slip_perp))*(np.log10(math.exp(1)))

        logfinal = A1 + B
        #pdb.set_trace()

    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf

def posterior_GPS_InSAR_finite_fault_Maduo(model,others):

    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb
    import time
    trired = others[0]
    p      = others[1]
    q      = others[2]
    r      = others[3]

    #grn_GPS     = others[4]
    #datavec_GPS = others[5]
    
    #grn_InSARasc     = others[6]
    #datavec_InSARasc = others[7]
    
    #grn_InSARdec     = others[8]
    #datavec_InSARdec = others[9]

    
    path='/mnt/hdisk2/gg_wei/Bay_inversion/case_maduo/'
    grn_GPS = np.load(path+'grn_GPS.npy',mmap_mode='c')
    datavec_GPS = np.load(path+'datavec_GPS.npy',mmap_mode='c')
    grn_InSARasc = np.load(path+'grn_InSARasc.npy',mmap_mode='c')
    datavec_InSARasc = np.load(path+'datavec_InSARasc.npy',mmap_mode='c')
    grn_InSARdec = np.load(path+'grn_InSARdec.npy',mmap_mode='c')
    datavec_InSARdec = np.load(path+'datavec_InSARdec.npy',mmap_mode='c')
    #print("sample taken(s): {}".format(time.time() - t1))

    W_GPS = others[4]
    W_asc = others[5]
    W_dec = others[6]
    
    Mw = others[7]
    
    
    #model parameter
    numTDE = trired.shape[0]
    slip      = model[0:numTDE*2]
    slip_para = model[0:numTDE]
    slip_perp = model[numTDE:numTDE*2]
    hyperpara = model[numTDE*2:numTDE*2+4]
    
    '''
    #get the hyper parameters: scale factor 1, scale factor 2
    '''
    sigma1 =  10**hyperpara[0] #GPS
    sigma2 =  10**hyperpara[1] #InSARasc
    sigma3 =  10**hyperpara[2] #InSARdec
    rhosq  =  10**hyperpara[3] #laplacian
    '''
    #calculate the moment magnitude
    '''
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    momentmag = calc_moment(trired,p,q,r,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-1 or momentmag > Mw+1:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf
    #pdb.set_trace() 
    '''
    #calculate the laplacian smoothing
    '''
    #t1 = time.time()
    obfnslip,ltl = slipprior(trired,p,q,r,slip)    
    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf
    #pdb.set_trace() 
    objfnllikeli_GPS,resdata_GPS           = likelinew(slip,grn_GPS,datavec_GPS,W_GPS)
    objfnllikeli_InSARasc,resdata_InSARasc = likelinew(slip,grn_InSARasc,datavec_InSARasc,W_asc)
    objfnllikeli_InSARdec,resdata_InSARdec = likelinew(slip,grn_InSARdec,datavec_InSARdec,W_dec)

    numdata_GPS = datavec_GPS.size
    numdata_InSARasc = datavec_InSARasc.size
    numdata_InSARdec = datavec_InSARdec.size

    #print("sample taken(s): {}".format(time.time() - t1))
    
    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
    except:
        #print("Matrix of ltl  positive definite")
        logfinal =  -9e15
    else:

        #for GPS data likehood
        datanumval_GPS= numdata_GPS*2
        A1 = -numdata_GPS/2*np.log10(sigma1) + datanumval_GPS - (1/(2*sigma1))*objfnllikeli_GPS*(np.log10(math.exp(1)))
        
        #for InSAR asc data likehood
        datanumval_InSARasc = numdata_InSARasc*2
        A2 = -numdata_InSARasc/2*np.log10(sigma2) + datanumval_InSARasc - (1/(2*sigma2))*objfnllikeli_InSARasc*(np.log10(math.exp(1)))
        #for InSAR dec data likehood
        datanumval_InSARdec = numdata_InSARdec*2
        A3 = -numdata_InSARdec/2*np.log10(sigma3) + datanumval_InSARdec - (1/(2*sigma3))*objfnllikeli_InSARdec*(np.log10(math.exp(1)))
        
        #for laplacian
        B  = -(numTDE*2)/2*np.log10(rhosq)+invltlval - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1)))
        #logfinal = A1 + A2 + A3 + B
        #add Mw constraints
        sigma4 = 10**(-2)
        D =  -1/2*np.log10(sigma4)-(1/(2*sigma4))*(momentmag-Mw)*(momentmag-Mw)*(np.log10(math.exp(1)))
        logfinal = A1 + A2 + A3 + B + D
    #print(type(logfinal))
    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf




def posterior_GPS_InSAR_rectangular_source(model,others):
    #2022.4.26,written
    #this is suitable for solving for several rectangular_source
    from syn import forward_model_GPS_cutde
    from syn import forward_model_InSAR_cutde
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb

    subloc           = others[0]    #GPS
    subdisp          = others[1]    #
    weight_GPS       = others[2]    #

    InSARasc         = others[3]         #level
    weight_InSARasc  = others[4]         #
    InSARdec         = others[5]   #
    weight_InSARdec  = others[6]

    SARasc           = others[7]         #level
    weight_SARasc    = others[8]         #
    SARdec           = others[9]   #
    weight_SARdec    = others[10]

    Mw = others[11]

    surf_trace = others[12]

    #rake = others[9]

    #read input data
    #dips
    dips = model[0:8]
    #widths
    widths = model[8:16]
    # strike slip vector
    slipvec1 = model[16:24]
    # dip slip vector
    slipvec2 = model[24:32]
    '''
    #get the hyper parameters: scale factor 1, scale factor 2
    '''
    sigma1  = 10**model[32]#GPS
    sigma2  = 10**model[33]#InSARasc
    sigma3  = 10**model[34]#InSARdec
    sigma4  = 10**model[35]#SARdec
    sigma5  = 10**model[36]#SARdec
    '''
    #geometry for master trace
    '''
    p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source_multi_segment(surf_trace,dips,widths)
    #pdb.set_trace()
    #calculate the moment magnitude
    slipvec = np.sqrt(slipvec1**2+slipvec2**2)
    slip_c = slipvec.reshape(slipvec.size,1)
    allslip = np.hstack((slip_c,slip_c))
    allslip = allslip.reshape((-1,1))
    momentmag = calc_moment(trired,p,q,r,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-1 or momentmag > Mw+1:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf
    
    '''
    forward modeling for GPS data
    '''
    #pdb.set_trace()
    objfnllikeli1,resdata1 = forward_model_GPS_cutde(subloc,subdisp,weight_GPS,trired,p,q,r,slipvec1,slipvec2)
    '''
    forward modeling for InSAR data
    '''
    #Ascend data
    InSARcoord1 = InSARasc[:,0:3]
    InSARvec1   = InSARasc[:,3:6]
    InSARlos1   = InSARasc[:,6]
    #pdb.set_trace()
    objfnllikeli2,resdata2 = forward_model_InSAR_cutde(InSARcoord1,InSARlos1,InSARvec1,weight_InSARasc,trired,p,q,r,slipvec1,slipvec2)
    
    #Descend data
    InSARcoord2 = InSARdec[:,0:3]
    InSARvec2   = InSARdec[:,3:6]
    InSARlos2   = InSARdec[:,6]
    objfnllikeli3,resdata3 = forward_model_InSAR_cutde(InSARcoord2,InSARlos2,InSARvec2,weight_InSARdec,trired,p,q,r,slipvec1,slipvec2)

    #Ascend offset data
    SARcoord1 = SARasc[:,0:3]
    SARvec1   = SARasc[:,3:6]
    SARlos1   = SARasc[:,6]
    #pdb.set_trace()
    objfnllikeli4,resdata4 = forward_model_InSAR_cutde(SARcoord1,SARlos1,SARvec1,weight_SARasc,trired,p,q,r,slipvec1,slipvec2)

    #Descend offset data
    SARcoord2 = SARdec[:,0:3]
    SARvec2   = SARdec[:,3:6]
    SARlos2   = SARdec[:,6]
    objfnllikeli5,resdata5 = forward_model_InSAR_cutde(SARcoord2,SARlos2,SARvec2,weight_SARdec,trired,p,q,r,slipvec1,slipvec2)

    #pdb.set_trace()
    '''
    #obtain log of posterior
    '''
    #pdb.set_trace()
    #for GPS data likehood
    numdata1 = subloc.size    
    datanumval1  = 2*numdata1
    A1 =  -numdata1/2*np.log10(sigma1) - (1/(2*sigma1))*objfnllikeli1*(np.log10(math.exp(1)))
    #for InSAR ascend data likehood
    numdata2 = InSARlos1.size
    datanumval2  = 2*numdata2
    A2 =  -numdata2/2*np.log10(sigma2) - (1/(2*sigma2))*objfnllikeli2*(np.log10(math.exp(1)))
    #for InSAR descend data likehood
    numdata3 = InSARlos2.size
    datanumval3 = 2*numdata3
    A3 =  -numdata3/2*np.log10(sigma3)  - (1/(2*sigma3))*objfnllikeli3*(np.log10(math.exp(1)))
    
    #for SAR ascend offset data likehood
    numdata4 = SARlos1.size
    datanumval4  = 2*numdata4
    A4 =  -numdata4/2*np.log10(sigma4) - (1/(2*sigma4))*objfnllikeli4*(np.log10(math.exp(1)))
    #for SAR descend offset data likehood
    numdata5 = SARlos2.size
    datanumval5 = 2*numdata5
    A5 =  -numdata5/2*np.log10(sigma5) - (1/(2*sigma5))*objfnllikeli5*(np.log10(math.exp(1)))

    logfinal = A1 + A2 + A3 + A4 + A5
    #print(type(logfinal))
    
    pdf = np.float64(logfinal)
    if pdf == float('-inf') or pdf == float('inf') or np.isnan(pdf) or pdf is None:
        logfinal = -9e15
    return pdf

def posterior_InSAR_finite_rect(model,others):
    '''
    added, 15/11/2023
    using multiple InSAR datasets to estimate finite fault model with rectangular subfaults
    here we have three InSARdata sets
    '''   
    from syn import grn_func_InSAR_rect_ffi
    import math
    from math import radians,cos,sin
    import numpy as np
    from scipy.linalg import cholesky
    import pdb

    #get observatios
    InSARdata1       = others[0]    #
    W_data1          = others[1]    #
    
    InSARdata2       = others[2]         #l
    W_data2          = others[3]         #
    
    InSARdata3       = others[4]   #
    W_data3          = others[5]

    Mw               = others[6]         #l

    maxdep           = others[7]
    surftrace        = others[8]
    disct_z          = others[9]
    rake             = others[10]
    numpatch         = others[11]
    
    #get the setting of parameters
    slip        = model[0:2*numpatch]
    slip_para   = slip[0:numpatch]
    slip_perp   = slip[numpatch:2*numpatch] 
    
    geo_model   = model[2*numpatch:2*numpatch+2]
    
    #get the hyper parameters: scale factor 1, scale factor 2
    sigma1      = 10**model[2*numpatch+2]#for data1
    sigma2      = 10**model[2*numpatch+3]#for data2, power into actual value
    sigma3      = 10**model[2*numpatch+4]#for data3
    rhosq       = 10**model[2*numpatch+5]#for laplacian smoothing
    
    #make the geometry  for the fault
    p,q,r,trired,ang,xfault,yfault,zfault = makemesh_rect_source_onlydip(maxdep,geo_model,surftrace,disct_z)

    '''
    #calculate the moment magnitude and reject those with obviously deviating from the resonable mangnitude
    '''
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    momentmag = calc_moment_rect(trired,p,q,r,allslip)
    # print(momentmag)
    # #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-1 or momentmag > Mw+1:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf
    #pdb.set_trace() 
    '''
    #calculate the laplacian smoothing
    '''
    #t1 = time.time()
    # pdb.set_trace()
    obfnslip,ltl = slipprior_rect(trired,p,q,r,slip)    
    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf
    
    #calculate green functions
    #data 1
    InSARcoord1 = InSARdata1[:,0:3]
    InSARvec1   = InSARdata1[:,3:6]
    InSARlos1   = InSARdata1[:,6]

    grn1,datavec1 = grn_func_InSAR_rect_ffi(InSARcoord1,InSARlos1,trired,p,q,r,rake,InSARvec1)
  
    #data 2
    InSARcoord2 = InSARdata2[:,0:3]
    InSARvec2   = InSARdata2[:,3:6]
    InSARlos2   = InSARdata2[:,6]
    #pdb.set_trace()
    grn2,datavec2 = grn_func_InSAR_rect_ffi(InSARcoord2,InSARlos2,trired,p,q,r,rake,InSARvec2)

    #data 3
    InSARcoord3 = InSARdata3[:,0:3]
    InSARvec3   = InSARdata3[:,3:6]
    InSARlos3   = InSARdata3[:,6]
    #pdb.set_trace()
    grn3,datavec3 = grn_func_InSAR_rect_ffi(InSARcoord3,InSARlos3,trired,p,q,r,rake,InSARvec3)     
    
    '''
    calculate data likehood
    '''
    
    objfnllikeli_InSAR1,resdata_InSAR1 = likelinew(slip,grn1,datavec1,W_data1)
    objfnllikeli_InSAR2,resdata_InSAR1 = likelinew(slip,grn2,datavec2,W_data2)
    objfnllikeli_InSAR3,resdata_InSAR1 = likelinew(slip,grn3,datavec3,W_data3)

    numdata1 = datavec1.size
    numdata2 = datavec2.size
    numdata3 = datavec3.size
   
    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
    except:
        #print("Matrix of ltl  positive definite")
        logfinal =  -9e15
    else:

        #for InSARdata1
        datanumval_data1= numdata1*2
        A1 = -numdata1/2*np.log10(sigma1) + datanumval_data1 - (1/(2*sigma1))*objfnllikeli_InSAR1*(np.log10(math.exp(1)))

        #for InSARdata2
        datanumval_data2 = numdata2*2
        A2 = -numdata2/2*np.log10(sigma2) + datanumval_data2 - (1/(2*sigma2))*objfnllikeli_InSAR2*(np.log10(math.exp(1)))
        #for InSARdata3
        datanumval_data3 = numdata3*2
        A3 = -numdata3/2*np.log10(sigma3) + datanumval_data3 - (1/(2*sigma3))*objfnllikeli_InSAR3*(np.log10(math.exp(1)))
        
        #for laplacian
        B  = -(numpatch*2)/2*np.log10(rhosq)+invltlval - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1)))
        #logfinal = A1 + A2 + A3 + B
        #add Mw constraints
        #sigma4 = 10**(-2)
        sigma4 = 10**(-4)
        D =  -1/2*np.log10(sigma4)-(1/(2*sigma4))*(momentmag-Mw)*(momentmag-Mw)*(np.log10(math.exp(1)))
        logfinal = A1 + A2 + A3 + B + D
    #print(type(logfinal))
    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf

 

def posterior_InSAR_rect(model,others):
    '''
    added, 9/11/2023
    using multiple InSAR datasets to estimate a rectangular source
    
    here we have three InSARdata sets
    '''
    from syn import forward_model_InSAR
    import math
    from math import radians,cos,sin
    import numpy as np
    import pdb

    #get observatios
    InSARdata1       = others[0]    #
    W_data1          = others[1]    #
    
    InSARdata2       = others[2]         #l
    W_data2          = others[3]         #
    
    InSARdata3       = others[4]   #
    W_data3          = others[5]

    Mw               = others[6]         #l
    
    #get the setting of parameters
    x_east        = model[0]
    y_north       = model[1]
    centri_depth  = model[2]
    strike        = model[3]
    dip           = model[4]
    length        = model[5]
    width         = model[6]
    rake          = model[7]#the input rake is in degrees
    rake_  = radians(rake)   #converting it into radians
    
    slip          = model[8]
    slip = slip.reshape(1,1)
  
    #get the hyper parameters: scale factor 1, scale factor 2
    
    sigma1  = 10**model[9]#for  data1
    sigma2  = 10**model[10]#for data2, power into actual value
    sigma3  = 10**model[11]#for data3

    #make the geometry  for the fault
    
    #pdb.set_trace()

    p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source(x_east,y_north,centri_depth,strike,dip,length,width)
    # pdb.set_trace()
    #get slip components
    ss = slip*cos(rake_)#strike-slip
    ds = slip*sin(rake_)#dip-slip
    
    slip_c = np.array([slip])
    rake_c = np.array([rake])
    #Data 1
    InSARcoord1 = InSARdata1[:,0:3]
    InSARvec1   = InSARdata1[:,3:6]
    InSARlos1   = InSARdata1[:,6]
    numdata1    = InSARdata1.shape[0]
    objfnllikeli1,resdata1 = forward_model_InSAR(InSARcoord1,InSARlos1,InSARvec1,W_data1,\
                                                 trired,p,q,r,strike,dip,slip_c,rake_c)
    # pdb.set_trace()
    #Data 2
    InSARcoord2 = InSARdata2[:,0:3]
    InSARvec2   = InSARdata2[:,3:6]
    InSARlos2   = InSARdata2[:,6]
    numdata2    = InSARdata2.shape[0]
    objfnllikeli2,resdata2 = forward_model_InSAR(InSARcoord2,InSARlos2,InSARvec2,W_data2,\
                                                 trired,p,q,r,strike,dip,slip_c,rake_c)

    #Data 3
    InSARcoord3 = InSARdata3[:,0:3]
    InSARvec3   = InSARdata3[:,3:6]
    InSARlos3   = InSARdata3[:,6]
    numdata3    = InSARdata3.shape[0]
    objfnllikeli3,resdata3 = forward_model_InSAR(InSARcoord3,InSARlos3,InSARvec3,W_data3,\
                                                 trired,p,q,r,strike,dip,slip_c,rake_c)

    #calculate the moment magnitude
    unit_slip = np.ones((2,1))#because a rectanguar source is equal to two triangular source
    allslip = unit_slip*slip
    momentmag = calc_moment(trired,p,q,r,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-1 or momentmag > Mw+1:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf
    
    '''
    obtain log of posterior
    '''
    #data likehood
    datanumval1  = 2*numdata1
    datanumval2  = 2*numdata2
    datanumval3  = 2*numdata3
    A1 =  -numdata1/2*np.log10(sigma1) + datanumval1 - (1/(2*sigma1))*objfnllikeli1*(np.log10(math.exp(1)))
    A2 =  -numdata2/2*np.log10(sigma2) + datanumval2 - (1/(2*sigma2))*objfnllikeli2*(np.log10(math.exp(1)))
    A3 =  -numdata3/2*np.log10(sigma3) + datanumval3 - (1/(2*sigma3))*objfnllikeli3*(np.log10(math.exp(1)))
    
    logfinal = A1 + A2 + A3
    
    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf 


def posterior_GPS_level_rect(model,others):

    #this is suitable for fault
    from syn import grn_func_level_rect
    from syn import grn_func_GPS_rect
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb

    subloc1           = others[0]    #GPS
    subdisp1          = others[1]    #
    weight_matrix1    = others[2]    #

    subloc2      = others[3]         #level
    subdisp2     = others[4]         #
    weight_matrix2    = others[5]   #
    
    Mw = others[6]


    x_east        = model[0]
    y_north       = model[1]
    centri_depth  = model[2]
    strike        = model[3]
    dip           = model[4]
    length        = model[5]
    width         = model[6]
    rake          = model[7]
    slip          = model[8]
    slip = slip.reshape(1,1)

    '''
    #get the hyper parameters: scale factor 1, scale factor 2
    '''
    sigma1  = 10**model[9]#3-D data,GPS,convert log in
    sigma2  = 10**model[10]#level, log into actual value

    '''
    #make the geometry  for the fault
    '''
    #pdb.set_trace()

    p,q,r,trired,xfau,yfau,zfau = makemesh_rectangular_source(x_east,y_north,centri_depth,strike,dip,length,width)
    
    #pdb.set_trace()
    #calculate the moment magnitude
    unit_slip = np.ones((2,1))
    allslip = unit_slip*slip
    momentmag = calc_moment(trired,p,q,r,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-1 or momentmag > Mw+1:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf

    '''
    #calculate the likelihood function of obs data
    '''
    # Calculate greens function, GPS
    grn1,datavec1 = grn_func_GPS_rect(subloc1,subdisp1,trired,p,q,r,rake)
    # if NaN exists
    index = np.where(np.isnan(grn1))
    grn1[index] == 0

    numdata1 = datavec1.size # number for data, 3*GPS_station_num
    #pdb.set_trace()
    objfnllikeli1,resdata1 = likelinew_GPS(slip,grn1,datavec1,weight_matrix1)

    # Calculate greens function, level
    grn2,datavec2 = grn_func_level_rect(subloc2,subdisp2,trired,p,q,r,rake)
    # if NaN exists
    index = np.where(np.isnan(grn2))
    grn2[index] == 0
    #pdb.set_trace()
    numdata2 = datavec2.size # number for data, 3*GPS_station_num
    #pdb.set_trace()
    objfnllikeli2,resdata2 = likelinew_GPS(slip,grn2,datavec2,weight_matrix2)
    '''
    obtain log of posterior
    '''
    #for 3-D data likehood
    datanumval1  = 2*numdata1
    datanumval2  = 2*numdata2
    A1 =  -numdata1/2*np.log10(sigma1) + datanumval1 - (1/(2*sigma1))*objfnllikeli1*(np.log10(math.exp(1)))
    A2 =  -numdata2/2*np.log10(sigma2) + datanumval2 - (1/(2*sigma2))*objfnllikeli2*(np.log10(math.exp(1)))
    
    logfinal = A1 + A2
    
    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf



def posterior_GPS_level(model,others):
    #this is suitable for fault
    from syn import grn_func_level
    from syn import grn_func_GPS
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb

    disct_z     = others[0]         #disct_z
    surftrace = others[1]         #surftrace

    maxdep      = others[2]         #
    Mw          = others[3]         #
    rake        = others[4]

    subloc1           = others[5]    #GPS
    subdisp1          = others[6]    #
    weight_matrix1    = others[7]    #

    subloc2      = others[8]         #level
    subdisp2     = others[9]         #
    weight_matrix2    = others[10]   #

    grn1 = others[11] 
    datavec1 = others[12] 
    grn2 = others[13] 
    datavec2= others[14] 
    p = others[15] 
    q = others[16] 
    r = others[17] 
    trired = others[18] 
    '''
    #make the triangular element for the fault
    '''
    #geo = model[0:4]#D1 D2 S1 S2
    #p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,geo,surftrace,disct_z)

    '''
    #get the slip values
    '''
    numpar = trired.shape[0]#number of total TDEs
    
    #pdb.set_trace()
    #total slip
    slip =  model[3:2*numpar+3]#this is  modified as 10, because we introduce sigma3
    slip_para = slip[0:numpar]#slip component parallel the main rake
    slip_perp = slip[numpar:2*numpar]#slip component perpendicular the main rake

    #calculate the moment magnitude
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    momentmag = calc_moment(trired,p,q,r,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-1 or momentmag > Mw+1:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf
    
    '''
    #get the hyper parameters: scale factor 1, scale factor 2, smooth parameter
    '''
    sigma1  = 10**model[0]#3-D data,GPS,convert log in
    sigma2  = 10**model[1]#level, log into actual value
    #rhosq1  = 10**model[6]#smooth parameter1
    #rhos  = 10**model[7]#
    rhosq  = 10**model[2]
    #sigma3 = 10**model[7]
    '''
    #calculate the slip prior probability,laplacian regularity
    '''
    #pdb.set_trace()
    #fault 
    #obfnslip,reslaplac,ltl = slipprior(trired,p,q,r,slip)
    obfnslip,ltl = slipprior(trired,p,q,r,slip)
    #smooth is not ok
    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf
    '''
    #calculate the likelihood function of obs data
    '''
    # Calculate greens function, GPS
    #grn1,datavec1 = grn_func_GPS(subloc1,subdisp1,trired,p,q,r,rake)
    # if NaN exists
    index = np.where(np.isnan(grn1))
    grn1[index] == 0

    numdata1 = datavec1.size # number for data, 3*GPS_station_num
    
    objfnllikeli1,resdata1 = likelinew_GPS(slip,grn1,datavec1,weight_matrix1)

    # Calculate greens function, level
    #grn2,datavec2 = grn_func_level(subloc2,subdisp2,trired,p,q,r,rake)
    # if NaN exists
    index = np.where(np.isnan(grn2))
    grn2[index] == 0
    #pdb.set_trace()
    numdata2 = datavec2.size # number for data, 3*GPS_station_num
    #pdb.set_trace()
    objfnllikeli2,resdata2 = likelinew_GPS(slip,grn2,datavec2,weight_matrix2)

    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
        #invltlval1 = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl1))))
        #invltlval2 = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl2))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        logfinal =  -9e15
    else:

        #for 3-D data likehood
        datanumval1  = 2*numdata1
        datanumval2  = 2*numdata2
        A1 =  -numdata1/2*np.log10(sigma1)  - (1/(2*sigma1))*objfnllikeli1*(np.log10(math.exp(1)))
        A2 =  -numdata2/2*np.log10(sigma2)  - (1/(2*sigma2))*objfnllikeli2*(np.log10(math.exp(1)))
        #for prior constrains,using laplacian regularity,slip_para,slip_perp(slip1),for fault 1
        #B1 = -numpar1*2/2*np.log10(rhosq1)+invltlval1 - (1/(2*rhosq1))*obfnslip1*(np.log10(math.exp(1)))
        #B2 = -numpar2*2/2*np.log10(rhosq2)+invltlval2 - (1/(2*rhosq2))*obfnslip2*(np.log10(math.exp(1)))
        #B = -numpar*2/2*np.log10(rhosq)+invltlval - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1)))
        B = -numpar*2/2*np.log10(rhosq) - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1)))
        #for prior constrains,using Gauss distribution,only for slip_perp, numpar slips
        #C = -numpar/2*np.log10(sigma3) + 1 - (1/sigma3)*((slip_perp.T).dot(slip_perp))*(np.log10(math.exp(1)))
        #for momment prior,0.02 unit, 0.0004
        sigma3 = (0.01)**2
        #C = -(1/(2*0.0009))*(momentmag-Mw)**2
        D =  -1/2*np.log10(sigma3)-(1/(2*sigma3))*(momentmag-Mw)*(momentmag-Mw)*(np.log10(math.exp(1)))
        logfinal = A1 + A2 + B + D
        #print(A1)
        #print(A2)
        #print(B)

    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf



def posterior_mm_InSAR3D_GPS(model,others):
    #this is suitable when one is master fault and one is master fault,that is two independent fault
    from syn import grn_func_InSAR
    from syn import grn_func_GPS
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb
    #pdb.set_trace()

    disct_z     = others[0]         #disct_z
    surftrace_m = others[1]         #surftrace
    surftrace_s = others[2]
    #con_point   = others[3]
    maxdep      = others[3]         #
    Mw          = others[4]         #
    rake        = others[5]

    subloc       = others[6]         #InSARloc
    subdisp      = others[7]         #InSARdisp
    weight_matrix= others[8]         #Cov  matrix

    subloc1      = others[9]         #GPSloc
    subdisp1     = others[10]         #GPSdisp
    weight_matrix1    = others[11]         #Cov  matrix

    '''
    #make the triangular element for the fault
    '''
    model_m = model[0:4]#D1 D2 S1 S2
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model_m,surftrace_m,disct_z)
    model_s = model[4:6]#D1 D2
    p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_masterfault_onlydip(maxdep,model_s,surftrace_s,disct_z)

    #get ensemble of two faults
    pnew = np.vstack((p,p_s))
    qnew = np.vstack((q,q_s))
    rnew = np.vstack((r,r_s))
    trirednew = np.vstack((trired,trired_s + p.shape[0]))

    '''
    #get the slip values
    '''
    numpar = trirednew.shape[0]#number of total TDEs
    numpar1 = trired.shape[0]#number of TDEs for fault1
    numpar2 = trired_s.shape[0]#number of TDEs for fault2
    #pdb.set_trace()
    #total slip
    slip =  model[9:2*numpar+9]#this is  modified as 10, because we introduce sigma3
    slip_para = slip[0:numpar]#slip component parallel the main rake
    #fault1 
    slip_para1 = slip_para[0:numpar1]
    #fault2
    slip_para2 = slip_para[numpar1:numpar]

    slip_perp = slip[numpar:2*numpar]#slip component perpendicular the main rake
    #fault1
    slip_perp1 = slip_perp[0:numpar1]
    #fault2
    slip_perp2 = slip_perp[numpar1:numpar]

    #get slip for fault1 and fault2,respectively
    slip1 = np.vstack((slip_para1,slip_perp1))
    slip2 = np.vstack((slip_para2,slip_perp2))

    #calculate the moment magnitude
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    momentmag = calc_moment(trirednew,pnew,qnew,rnew,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-1 or momentmag > Mw+1:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf
    #pdb.set_trace()

    '''
    #get the hyper parameters: scale factor 1, scale factor 2, smooth parameter
    '''
    sigma1  = 10**model[6]#3-D data, InSAR,convert log into actual value
    sigma2  = 10**model[7]#3-D data, GPS, log into actual value
    #rhosq1  = 10**model[7]#smooth parameter1
    #rhosq2  = 10**model[8]#
    rhosq  = 10**model[8]
    '''
    #calculate the slip prior probability,laplacian regularity
    '''

    #pdb.set_trace()
    #fault 1
    #obfnslip1,reslaplac1,ltl1 = slipprior(trired,p,q,r,slip1)
    #obfnslip2,reslaplac2,ltl2 = slipprior(trired_s,p_s,q_s,r_s,slip2)
    obfnslip,reslaplac,ltl = slipprior(trirednew,pnew,qnew,rnew,slip)
    #smooth is not ok
    #if obfnslip1 == float('inf') or obfnslip1 == float('-inf'):
    #    logfinal = -9e15
    #    pdf = np.float64(logfinal)
    #    return pdf
    #if obfnslip2 == float('inf') or obfnslip2 == float('-inf'):
    #    logfinal = -9e15
    #    pdf = np.float64(logfinal)
    #    return pdf

    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf


    '''
    #calculate the likelihood function of obs data
    '''
    # Calculate greens function, InSAR
    grn,datavec = grn_func_GPS(subloc,subdisp,trirednew,pnew,qnew,rnew,rake)
    # if NaN exists
    index = np.where(np.isnan(grn))
    grn[index] == 0

    numdata = datavec.size # number for data, 3*GPS_station_num
    #pdb.set_trace()
    objfnllikeli,resdata = likelinew_GPS(slip,grn,datavec,weight_matrix)

    # Calculate greens function, GPS
    grn1,datavec1 = grn_func_GPS(subloc1,subdisp1,trirednew,pnew,qnew,rnew,rake)
    # if NaN exists
    index = np.where(np.isnan(grn1))
    grn1[index] == 0
    #pdb.set_trace()
    numdata1 = datavec1.size # number for data, 3*GPS_station_num
    #pdb.set_trace()
    objfnllikeli1,resdata1 = likelinew_GPS(slip,grn1,datavec1,weight_matrix1)


    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
        #invltlval1 = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl1))))
        #invltlval2 = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl2))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        logfinal =  -9e15
    else:

        #for 3-D data likehood
        datanumval = 2*numdata
        datanumval1 = 2*numdata1
        A1 = -numdata/2*np.log10(sigma1) + datanumval - (1/(2*sigma1))*objfnllikeli*(np.log10(math.exp(1)))
        A2 = -numdata1/2*np.log10(sigma2) + datanumval1 - (1/(2*sigma2))*objfnllikeli1*(np.log10(math.exp(1)))
        #for prior constrains,using laplacian regularity,slip_para,slip_perp(slip1),for fault 1
        #B1 = -numpar1*2/2*np.log10(rhosq1)+invltlval1 - (1/(2*rhosq1))*obfnslip1*(np.log10(math.exp(1)))
        #B2 = -numpar2*2/2*np.log10(rhosq2)+invltlval2 - (1/(2*rhosq2))*obfnslip2*(np.log10(math.exp(1)))
        B = -numpar/2*np.log10(rhosq)+invltlval - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1))) 
        #for prior constrains,using Gauss distribution,only for slip_perp, numpar slips
        #B2 = -numpar/2*np.log10(sigma3) + 1 - (1/sigma3)*((slip_perp.T).dot(slip_perp))*(np.log10(math.exp(1)))

        logfinal = A1 + A2 + B

    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf


def posterior_mm_InSAR(model,others):
    #this is suitable when one is master fault and one is master fault,that is two independent fault
    from syn import grn_func_InSAR
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb
    #pdb.set_trace()

    disct_z     = others[0]         #disct_z
    surftrace_m = others[1]         #surftrace
    surftrace_s = others[2]
    #con_point   = others[3]
    maxdep      = others[3]         #
    Mw          = others[4]         #
    rake        = others[5]
    InSARasc    = others[6]         #InSARasc
    InSARdec    = others[7]         #InSARdec
    inv_cov_asc    = others[8]         #Cov  matrix
    inv_cov_dec    = others[9]        #Cov  matrix

    '''
    #make the triangular element for the fault
    '''
    model_m = model[0:4]#D1 D2 S1 S2
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_maduo(maxdep,model_m,surftrace_m,disct_z)
    model_s = model[4:8]#D1 D2 S1 S2 
    p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_maduo(maxdep,model_s,surftrace_s,disct_z)

    #get ensemble of two faults
    pnew = np.vstack((p,p_s))
    qnew = np.vstack((q,q_s))
    rnew = np.vstack((r,r_s))
    trirednew = np.vstack((trired,trired_s + p.shape[0]))

    '''
    #get the slip values
    '''
    numpar = trirednew.shape[0]#number of total TDEs
    numpar1 = trired.shape[0]#number of TDEs for fault1
    numpar2 = trired_s.shape[0]#number of TDEs for fault2
    #pdb.set_trace()
    #total slip
    slip =  model[12:2*numpar+12]#this is  modified as 10, because we introduce sigma3
    slip_para = slip[0:numpar]#slip component parallel the main rake
    #fault1 
    slip_para1 = slip_para[0:numpar1]
    #fault2
    slip_para2 = slip_para[numpar1:numpar]

    slip_perp = slip[numpar:2*numpar]#slip component perpendicular the main rake
    #fault1
    slip_perp1 = slip_perp[0:numpar1]
    #fault2
    slip_perp2 = slip_perp[numpar1:numpar]

    #get slip for fault1 and fault2,respectively
    slip1 = np.vstack((slip_para1,slip_perp1))
    slip2 = np.vstack((slip_para2,slip_perp2))


    #calculate the moment magnitude
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    momentmag = calc_moment(trirednew,pnew,qnew,rnew,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-1 or momentmag > Mw+1:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf
    #pdb.set_trace()
    '''
    #get the hyper parameters: scale factor 1, scale factor 2, smooth parameter
    '''
    sigma1  = 10**model[8]#ascend data, convert log into actual value
    sigma2  = 10**model[9]#desend data, log into actual value
    rhosq1  = 10**model[10]#smooth parameter1
    rhosq2  = 10**model[11]#
    #if we want to apply Gauss prior for the perpendcular slips
    #we need add a parameter to scale variance.
    #sigma3 =  10**model[11]

    '''
    #calculate the slip prior probability,laplacian regularity
    '''

    #pdb.set_trace()
    #fault 1
    obfnslip1,reslaplac1,ltl1 = slipprior(trired,p,q,r,slip1)
    obfnslip2,reslaplac2,ltl2 = slipprior(trired_s,p_s,q_s,r_s,slip2)

    #smooth is not ok
    if obfnslip1 == float('inf') or obfnslip1 == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf
    if obfnslip2 == float('inf') or obfnslip2 == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf



    '''
    #calculate the likelihood function of obs data
    '''
    # Calculate greens function
    #Ascend data
    InSARcoord1 = InSARasc[:,0:3]
    InSARvec1   = InSARasc[:,3:6]
    InSARlos1   = InSARasc[:,6]
    grn1,datavec1 = grn_func_InSAR(InSARcoord1,InSARlos1,trirednew,pnew,qnew,rnew,rake,InSARvec1)

    #Descend data
    InSARcoord2 = InSARdec[:,0:3]
    InSARvec2   = InSARdec[:,3:6]
    InSARlos2   = InSARdec[:,6]
    grn2,datavec2 = grn_func_InSAR(InSARcoord2,InSARlos2,trirednew,pnew,qnew,rnew,rake,InSARvec2)

    k1      = np.where(np.isnan(grn1))
    grn1[k1] = 0

    k2      = np.where(np.isnan(grn2))
    grn2[k2] = 0

    #grn = np.vstack((grn1,grn2))
    #datavec = np.vstack((datavec1,datavec2))
    numdata1 = InSARlos1.size
    numdata2 = InSARlos2.size

    objfnllikeli1,resdata1 = likelinew(slip,grn1,InSARlos1,sigma1,inv_cov_asc)
    objfnllikeli2,resdata2 = likelinew(slip,grn2,InSARlos2,sigma2,inv_cov_dec)

    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        #invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
        invltlval1 = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl1))))
        invltlval2 = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl2))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        logfinal =  -9e15
    else:

        #for ascend data likehood
        datanumval1 = 2*numdata1
        A1 = -numdata1/2*np.log10(sigma1) + datanumval1 - (1/(2*sigma1))*objfnllikeli1*(np.log10(math.exp(1)))
        #for descend data likehood
        datanumval2 = 2*numdata2
        A2 = -numdata2/2*np.log10(sigma2) + datanumval2 - (1/(2*sigma2))*objfnllikeli2*(np.log10(math.exp(1)))
        #for prior constrains,using laplacian regularity,slip_para,slip_perp(slip1),for fault 1
        B1 = -numpar1*2/2*np.log10(rhosq1)+invltlval1 - (1/(2*rhosq1))*obfnslip1*(np.log10(math.exp(1)))
        B2 = -numpar2*2/2*np.log10(rhosq2)+invltlval2 - (1/(2*rhosq2))*obfnslip2*(np.log10(math.exp(1)))
        
        #for prior constrains,using Gauss distribution,only for slip_perp, numpar slips
        #B2 = -numpar/2*np.log10(sigma3) + 1 - (1/sigma3)*((slip_perp.T).dot(slip_perp))*(np.log10(math.exp(1)))

        logfinal = A1 + A2 + B1 + B2

    if logfinal == float('-inf') or logfinal == float('inf'):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf

def posterior_ms_GPS(model,others):


    #this is suitable when one is master fault and one is slave fault
    from syn import grn_func_GPS
    import math
    import scipy
    import sys
    from scipy.linalg import cholesky
    import numpy as np
    import pdb
    #pdb.set_trace()

    disct_z     = others[0]         #disct_z
    surftrace_m = others[1]         #surftrace
    surftrace_s = others[2]
    con_point   = others[3]
    maxdep      = others[4]         #
    Mw          = others[5]         #
    rake        = others[6]
    GPScoord    = others[7]         #GPScoord
    GPSdata     = others[8]         #GPSdata
    weight_matrix   = others[9]     #weight matrix

    '''
    #make the triangular element for the fault
    '''
    model_m = model[0:4]#D1 D2 S1 S2
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model_m,surftrace_m,disct_z)
    model_s = model[4:6]#S1 S2
    p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_slavefault(model_s,surftrace_m,surftrace_s,disct_z,xfau,yfau,zfau,con_point)

    #get ensemble of two faults
    pnew = np.vstack((p,p_s))
    qnew = np.vstack((q,q_s))
    rnew = np.vstack((r,r_s))
    trirednew = np.vstack((trired,trired_s + p.shape[0]))

    #trirednew need be adjusted at connected point
    #con_point 1
    for i in range(0,disct_z+1):
        k = np.where(trirednew == i+p.shape[0])
        trirednew[k] = (disct_z+1)*(con_point -1)+i

    '''
    #get the slip values
    '''
    numpar = trirednew.shape[0]#number of TDEs
    #pdb.set_trace()
    slip =  model[9:2*numpar+9]#this is  modified as 9, because we introduce sigma3
    slip_para = slip[0:numpar]#slip component parallel the main rake
    slip_perp = slip[numpar:2*numpar]#slip component perpendicular the main rake

    #calculate the moment magnitude
    allslip = np.sqrt(slip_para**2+slip_perp**2)
    momentmag = calc_moment(trirednew,pnew,qnew,rnew,allslip)
    #print(momentmag)
    #if these given slips are much devieted from the ground truth, we should reject it
    if momentmag < Mw-0.5 or momentmag > Mw+0.5:
        logfinal = -9e15
        pdf = np.float64(logfinal)
        #print('momentmag flow')
        return pdf

    '''
    #get the hyper parameters: scale factor 1, scale factor 2, smooth parameter
    '''
    sigma1  = 10**model[6]#convert log into actual value
    
    rhosq   = 10**model[7]#smooth parameter

    #if we want to apply Gauss prior for the perpendcular slips
    #we need add a parameter to scale variance.
    sigma2 =  10**model[8]
    
    
    '''
    #calculate the slip prior probability,laplacian regularity
    '''

    #pdb.set_trace()
    obfnslip,reslaplac,ltl = slipprior(trirednew,pnew,qnew,rnew,slip)

    #smooth is not ok
    if obfnslip == float('inf') or obfnslip == float('-inf'):
        logfinal = -9e15
        pdf = np.float64(logfinal)
        return pdf

    '''
    #calculate the likelihood function of obs data
    '''
    # Calculate greens function
    grn,datavec = grn_func_GPS(GPScoord,GPSdata,trirednew,pnew,qnew,rnew,rake)
    # if NaN exists
    index = np.where(np.isnan(grn))
    grn[index] == 0

    numdata = datavec.size # number for data, 3*GPS_station_num
    #pdb.set_trace()
    objfnllikeli,resdata = likelinew_GPS(slip,grn,datavec,weight_matrix)


    '''
    obtain log of posterior
    '''
    try:
        #do not use np.linalg.cholesk, which is not consistent with matlab
        #invltlval = np.sum(np.log10(np.diag(cholesky(ltl))))
        invltlval = np.sum(np.log10(np.diag(np.linalg.cholesky(ltl))))
        #print(invltlval)
    except:
        #print("Matrix of ltl is not positive definite")
        logfinal =  -9e15
    else:

        #for GPS data likehood
        datanumval = 2*numdata
        A1 = -numdata/2*np.log10(sigma1) + datanumval - (1/(2*sigma1))*objfnllikeli*(np.log10(math.exp(1)))

        #for prior comsttrains,using laplacian regularity,for slip_para, and also slip_perp
        B1 = -(numpar*2)/2*np.log10(rhosq) + invltlval - (1/(2*rhosq))*obfnslip*(np.log10(math.exp(1)))
        #for prior constrains,using Gauss distribution,only for slip_perp, numpar slips
        B2 = -numpar/2*np.log10(sigma2) + 1 - (1/(2*sigma2))*(np.sum(slip_perp*slip_perp))*(np.log10(math.exp(1)))
        #
        logfinal = A1  + B1 + B2

    if np.isnan(logfinal):
        logfinal = -9e15
    pdf = np.float64(logfinal)
    return pdf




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

def slipprior_rect(trired,p,q,r,slip):
    import pdb 
    import  numpy as np
    from numpy import mat
    #% this function calculates the prior propability of the present state of
    #% slip model using the laplacian.
    slipvec = slip.reshape(slip.size,1)
    #slipall = slipall.flatten()

    #get the laplacian
    #pdb.set_trace()
    L = laplacian_rect(trired,p,q,r)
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

def laplacian_rect(trired,p,q,r):
    '''
    create laplacian matrix for rectangular patch
    13/4/2022
    '''
    import numpy as np
    import pdb
    numpar = trired.shape[0]
    #crate a laplace matrix
    laplac = np.zeros((numpar,numpar))

    for i in range(0,numpar):
        
        z = np.zeros(4)
        
        z[0] = r[int(trired[i,0]),0]
        z[1] = r[int(trired[i,1]),0]
        z[2] = r[int(trired[i,2]),0]
        z[3] = r[int(trired[i,3]),0]
        
        indi = trired[i,:]
        #judge if this patch reached to surface
        top_point = np.count_nonzero(z)        

        # now find the 4 patches sharing the edges
        # share 1st corners is in following patches:
        firedge = np.mod(np.where(trired == indi[0]),numpar)
        firedge = firedge[0] #get number of TED
        # share 2nd corners is in following patches:
        secedge = np.mod(np.where(trired == indi[1]),numpar)
        secedge = secedge[0]
        # share 3rd corners is in following patches:
        thiedge = np.mod(np.where(trired == indi[2]),numpar)
        thiedge = thiedge[0]
        # share 4th corners is in following patches:
        foredge = np.mod(np.where(trired == indi[3]),numpar)
        foredge = foredge[0]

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
        #find the triangle sharing 3rd and 4nd corners
        tri34 = []
        for j in range(0,thiedge.size):
            if np.where(foredge == thiedge[j])[0].size > 0:
                pos = np.where(foredge == thiedge[j])[0][0]
                shr1 = foredge[pos]
                if shr1 != i:
                    tri34.append(shr1)
        #ind the patch sharing 4th and 1st corners
        tri41 = []
        for j in range(0,foredge.size):
            if np.where(firedge == foredge[j])[0].size > 0:
                pos = np.where(firedge == foredge[j])[0][0]
                shr1 = firedge[pos]
                if shr1 != i:
                    tri41.append(shr1)

        tris = tri12 + tri23 + tri34 + tri41

        if len(tris) == 4:
            laplac[i,tris[0]] = 1
            laplac[i,tris[1]] = 1
            laplac[i,tris[2]] = 1
            laplac[i,tris[3]] = 1
            laplac[i,i] = -4
        if len(tris) ==3:

            laplac[i,tris[0]] = 1
            laplac[i,tris[1]] = 1
            laplac[i,tris[2]] = 1

            laplac[i,i] = -20
            if top_point == 2:
                #print(top_point)
                #pdb.set_trace()
                laplac[i,i] = -40

        if len(tris) ==2:

            laplac[i,tris[0]] = 1
            laplac[i,tris[1]] = 1

            laplac[i,i] = -20
            if top_point == 2:
                #print(top_point)
                #pdb.set_trace()
                laplac[i,i] = -40
    return laplac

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
    import pdb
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
         
        #pdb.set_trace()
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






'''
make liner inversion
'''

def lin_inv(surftrace, geo_model, subdisp, subloc, disct_x, disct_z, musq):
    #this function can estimate one slip component 
    from syn import grn_func
    from scipy.optimize import nnls
    import numpy as np
    
    #discreting fault plane
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh(geo_model,surftrace,disct_x,disct_z)

    #GPS data
    GPSdata = subdisp
    GPScoord = subloc
    grn1, datavector = grn_func(subloc,subdisp,trired,p,q,r)
    
    #laplacian regularization
    laplac = musq*laplacian(trired,p,q,r)
    
    numpar = trired.shape[0]
    numdata = GPSdata.size

    Amat = np.vstack([grn1,laplac])
    Bmat = np.vstack([datavector,np.zeros((numpar,1))])
    Bmat = Bmat.flatten()
    # Amat'*Amat*X=Amat'*Bmat, in case of equally weighted observation
    slipvec,res = nnls(Amat,Bmat)
    
    return p,q,r,trired,slipvec

def lin_inv_of_rect(surftrace,model,maxdep,disct_z,subloc,subdisp,musq,rake):
    #this function invert one fault using liner method,each patch is rectangular plane
    #this function estimates slip parallel rake and slip perpendicular rake
    from syn import grn_func_GPS_rect_ffi
    from scipy.optimize import lsq_linear
    import numpy as np
    import pdb
    import time
    #discreting fault plane
    #pdb.set_trace()
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_rect_source_onlydip(maxdep,model,surftrace,disct_z)
    
    #pdb.set_trace()
    t1 = time.time()
    grn1,datavec1 = grn_func_GPS_rect_ffi(subloc,subdisp,trired,p,q,r,rake)
    k      = np.where(np.isnan(grn1))
    grn1[k] = 0
    print("greenfunction time taken(s): {}".format(time.time() - t1))
    # pdb.set_trace()  # disabled for the public release
    #laplacian regularization for two slip component
    L = musq*laplacian_rect(trired,p,q,r)
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))
    
    numpar = trired.shape[0]

    #lower and upper bounds for slip component parallel with rake
    LBslip_1 = np.zeros(numpar)
    UBslip_1 = np.ones(numpar)*10
    #lower and upper bounds for slip component perpendicular with rake
    LBslip_2 = np.ones(numpar)*(-2)
    UBslip_2 = np.ones(numpar)*2

    LBslip = np.hstack((LBslip_1,LBslip_2))
    UBslip = np.hstack((UBslip_1,UBslip_2))

    #set weight for e (0.01m), n(0.01m) and u(0.03m) directions
    numdata = subloc.shape[0]
    we = np.ones(numdata)/0.01
    We = we.reshape(numdata,1)

    wn = np.ones(numdata)/0.01
    Wn = wn.reshape(numdata,1)

    wu = np.ones(numdata)/0.03
    Wu = wu.reshape(numdata,1)

    W = np.vstack((We,Wn,Wu))

    Amat = np.vstack([W*grn1,laplac])
    Bmat = np.vstack([W*datavec1,np.zeros((numpar*2,1))])#*2 means two slip components 

    #pdb.set_trace() 
    result = lsq_linear(Amat,Bmat.flatten(),bounds = (LBslip,UBslip),lsmr_tol='auto',verbose=0)
    slipvec = result.x
    return slipvec,p,q,r,trired



def lin_inv_of(surftrace,model,maxdep,disct_z,subloc,subdisp,musq,rake):
    #this function invert one fault using liner method
    #this function estimates slip parallel rake and slip perpendicular rake
    from syn import grn_func_GPS
    #from scipy.optimize import nnls
    from scipy.optimize import lsq_linear
    import numpy as np
    import pdb
    import time
    #discreting fault plane
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model,surftrace,disct_z)
    
    #pdb.set_trace()
    t1 = time.time()
    grn1,datavec1 = grn_func_GPS(subloc,subdisp,trired,p,q,r,rake)
    k      = np.where(np.isnan(grn1))
    grn1[k] = 0

    print("greenfunction time taken(s): {}".format(time.time() - t1))
    # pdb.set_trace()  # disabled for the public release
    numpar = trired.shape[0]
    #laplacian regularization for two slip component
    L = musq*laplacian(trired,p,q,r)
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))
    #pdb.set_trace() 
    #lower and upper bounds for slip component parallel with rake
    LBslip_1 = np.zeros(numpar)
    UBslip_1 = np.ones(numpar)*10
    #lower and upper bounds for slip component perpendicular with rake
    LBslip_2 = np.ones(numpar)*(-2)
    UBslip_2 = np.ones(numpar)*2

    LBslip = np.hstack((LBslip_1,LBslip_2))
    UBslip = np.hstack((UBslip_1,UBslip_2))
    
    #set weight for e (0.01m), n(0.01m) and u(0.03m) directions
    numdata = subloc.shape[0]
    we = np.ones(numdata)/0.01
    We = we.reshape(numdata,1)
    
    wn = np.ones(numdata)/0.01
    Wn = wn.reshape(numdata,1)

    wu = np.ones(numdata)/0.03
    Wu = wu.reshape(numdata,1)

    W = np.vstack((We,Wn,Wu))

 
    Amat = np.vstack([W*grn1,laplac])
    Bmat = np.vstack([W*datavec1,np.zeros((numpar*2,1))])#*2 means two slip components 
    
    #pdb.set_trace() 
    result = lsq_linear(Amat,Bmat.flatten(),bounds = (LBslip,UBslip),lsmr_tol='auto',verbose=0)
    slipvec = result.x     
    return slipvec,p,q,r,trired


def lin_inv_of_InSAR(surftrace,model,maxdep,disct_z,InSARasc,InSARdec,musq,rake):
    '''
    invert single fault,with InASRdata
    '''
    from syn import grn_func_InSAR
    #from scipy.optimize import nnls
    from scipy.optimize import lsq_linear
    import numpy as np
    import pdb
    import time
    #discreting fault plane
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model,surftrace,disct_z)

    #Ascend data
    InSARcoord1 = InSARasc[:,0:3]
    InSARvec1   = InSARasc[:,3:6]
    InSARlos1   = InSARasc[:,6]
    
    t1 = time.time()
    grn1,datavec1 = grn_func_InSAR(InSARcoord1,InSARlos1,trired,p,q,r,rake,InSARvec1)
    print("greenfunction time taken(s): {}".format(time.time() - t1))
    #Descend data
    InSARcoord2 = InSARdec[:,0:3]
    InSARvec2   = InSARdec[:,3:6]
    InSARlos2   = InSARdec[:,6]
    t1 = time.time()
    grn2,datavec2 = grn_func_InSAR(InSARcoord2,InSARlos2,trired,p,q,r,rake,InSARvec2)
    print("greenfunction time taken(s): {}".format(time.time() - t1))
    numpar = trired.shape[0]
    #laplacian regularization for two slip component
    L = musq*laplacian(trired,p,q,r)
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))
    
    #lower and upper bounds for slip component parallel with rake
    LBslip_1 = np.zeros(numpar)
    UBslip_1 = np.ones(numpar)*10
    #lower and upper bounds for slip component perpendicular with rake
    LBslip_2 = np.ones(numpar)*(-1)
    UBslip_2 = np.ones(numpar)*1

    LBslip = np.hstack((LBslip_1,LBslip_2))
    UBslip = np.hstack((UBslip_1,UBslip_2))

    grn = np.vstack(((1/0.01)*grn1,(1/0.02)*grn2))
    datavec = np.vstack(((1/0.01)*datavec1,(1/0.02)*datavec2))

    Amat = np.vstack([grn,laplac])
    Bmat = np.vstack([datavec,np.zeros((numpar*2,1))])#*2 means two slip components

    result = lsq_linear(Amat,Bmat.flatten(),bounds = (LBslip,UBslip),lsmr_tol='auto',verbose=0)
    slipvec = result.x
    return slipvec,p,q,r,trired

def lin_inv_InSAR(surftrace_master,model_master,surftrace_slave,model_slave,\
        maxdep,disct_z,InSARasc,InSARdec,musq,rake):
    '''
    invert intersecting fault(one master and one slave),with InASRdata
    '''
    from syn import grn_func_InSAR
    #from scipy.optimize import nnls
    from scipy.optimize import lsq_linear
    import numpy as np
    import pdb
    import time
    #discreting fault plane
    #p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model_master,surftrace_master,disct_z)
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_maduo(maxdep,model_master,surftrace_master,disct_z)
    #p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_slavefault(model_slave,surftrace_master,surftrace_slave,disct_z,xfau,yfau,zfau,con_point)
    p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_maduo(maxdep,model_slave,surftrace_slave,disct_z)
    #pdb.set_trace()
    #get ensemble of two faults
    pnew = np.vstack((p,p_s))
    qnew = np.vstack((q,q_s))
    rnew = np.vstack((r,r_s))
    trirednew = np.vstack((trired,trired_s + p.shape[0]))
    #pdb.set_trace()
    #trirednew need be adjusted at connected point
    #con_point 1
    #for i in range(0,disct_z+1):
    #    k = np.where(trirednew == i+p.shape[0])
    #    trirednew[k] = (disct_z+1)*(con_point -1)+i

    #Ascend data
    InSARcoord1 = InSARasc[:,0:3]
    InSARvec1   = InSARasc[:,3:6]
    InSARlos1   = InSARasc[:,6]

    t1 = time.time()
    grn1,datavec1 = grn_func_InSAR(InSARcoord1,InSARlos1,trirednew,pnew,qnew,rnew,rake,InSARvec1)
    print("greenfunction time taken(s): {}".format(time.time() - t1))
    #Descend data
    InSARcoord2 = InSARdec[:,0:3]
    InSARvec2   = InSARdec[:,3:6]
    InSARlos2   = InSARdec[:,6]
    t1 = time.time()
    grn2,datavec2 = grn_func_InSAR(InSARcoord2,InSARlos2,trirednew,pnew,qnew,rnew,rake,InSARvec2)
    print("greenfunction time taken(s): {}".format(time.time() - t1))

    #laplacian regularization for two slip component
    L = musq*laplacian(trirednew,pnew,qnew,rnew)
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))
    
    numpar = trirednew.shape[0]
    #lower and upper bounds for slip component parallel with rake
    LBslip_1 = np.zeros(numpar)
    UBslip_1 = np.ones(numpar)*10
    #lower and upper bounds for slip component perpendicular with rake
    LBslip_2 = np.ones(numpar)*(-4)
    UBslip_2 = np.ones(numpar)*4

    LBslip = np.hstack((LBslip_1,LBslip_2))
    UBslip = np.hstack((UBslip_1,UBslip_2))

    grn = np.vstack((grn1,grn2))
    datavec = np.vstack((datavec1,datavec2))
    
    k      = np.where(np.isnan(grn))
    grn[k] = 0
    Amat = np.vstack([grn,laplac])
    Bmat = np.vstack([datavec,np.zeros((numpar*2,1))])#*2 means two slip components

    result = lsq_linear(Amat,Bmat.flatten(),bounds = (LBslip,UBslip),lsmr_tol='auto',verbose=0)
    slipvec = result.x
    return slipvec,pnew,qnew,rnew,trirednew

def lin_inv_mm_InSAR(surftrace_master,model_master,surftrace_slave,model_slave,\
        maxdep,disct_z,InSARasc,InSARdec,musq,rake):
    '''
    invert intersecting fault(one master and one master),with InSARdata
    '''
    from syn import grn_func_InSAR
    #from scipy.optimize import nnls
    from scipy.optimize import lsq_linear
    import numpy as np
    import pdb
    import time
    #discreting fault plane
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_maduo(maxdep,model_master,surftrace_master,disct_z)
    p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_maduo(maxdep,model_slave,surftrace_slave,disct_z)


    #get ensemble of two faults
    pnew = np.vstack((p,p_s))
    qnew = np.vstack((q,q_s))
    rnew = np.vstack((r,r_s))
    trirednew = np.vstack((trired,trired_s + p.shape[0]))
    #pdb.set_trace()
    #trirednew need be adjusted at connected point
    #con_point 1
    #for i in range(0,disct_z+1):
    #    k = np.where(trirednew == i+p.shape[0])
    #    trirednew[k] = (disct_z+1)*(con_point -1)+i

    #Ascend data
    InSARcoord1 = InSARasc[:,0:3]
    InSARvec1   = InSARasc[:,3:6]
    InSARlos1   = InSARasc[:,6]

    t1 = time.time()
    grn1,datavec1 = grn_func_InSAR(InSARcoord1,InSARlos1,trirednew,pnew,qnew,rnew,rake,InSARvec1)
    print("greenfunction time taken(s): {}".format(time.time() - t1))
    #Descend data
    InSARcoord2 = InSARdec[:,0:3]
    InSARvec2   = InSARdec[:,3:6]
    InSARlos2   = InSARdec[:,6]
    t1 = time.time()
    grn2,datavec2 = grn_func_InSAR(InSARcoord2,InSARlos2,trirednew,pnew,qnew,rnew,rake,InSARvec2)
    print("greenfunction time taken(s): {}".format(time.time() - t1))

    #laplacian regularization for two slip component
    L = musq*laplacian(trirednew,pnew,qnew,rnew)
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))    

    numpar = trirednew.shape[0]
    #lower and upper bounds for slip component parallel with rake
    LBslip_1 = np.zeros(numpar)
    UBslip_1 = np.ones(numpar)*10
    #lower and upper bounds for slip component perpendicular with rake
    LBslip_2 = np.ones(numpar)*(-4)
    UBslip_2 = np.ones(numpar)*4

    LBslip = np.hstack((LBslip_1,LBslip_2))
    UBslip = np.hstack((UBslip_1,UBslip_2))

    grn = np.vstack((grn1,grn2))
    datavec = np.vstack((datavec1,datavec2))

    k      = np.where(np.isnan(grn))
    grn[k] = 0
    Amat = np.vstack([grn,laplac])
    Bmat = np.vstack([datavec,np.zeros((numpar*2,1))])#*2 means two slip components

    result = lsq_linear(Amat,Bmat.flatten(),bounds = (LBslip,UBslip),lsmr_tol='auto',verbose=0)
    slipvec = result.x
    return slipvec,pnew,qnew,rnew,trirednew

def lin_inv_mm_InSARlos_GPS_rect(surftrace_master,model_master,surftrace_slave,model_slave,\
        maxdep,disct_z,InSARasc,InSARdec,subloc,subdisp,musq,rake):
    '''
    invert intersecting fault(one master and one master),with InSAR los data and GPS data
    here finite-fault is represented by rectangular patches
    '''

    from syn import grn_func_InSAR_rect_ffi
    from syn import grn_func_GPS_rect_ffi
    #from scipy.optimize import nnls
    from scipy.optimize import lsq_linear
    import numpy as np
    import pdb
    import time


    #discreting fault plane,for master trace
    #segment1
    p1,q1,r1,trired1,ang,xfau,yfau,zfau = makemesh_rect_source_onlydip(maxdep,model_master,surftrace_master[0],disct_z)
    #segment2
    p2,q2,r2,trired2,ang,xfau,yfau,zfau = makemesh_rect_source_onlydip(maxdep,model_master,surftrace_master[1],disct_z) 
    #segment3
    p3,q3,r3,trired3,ang,xfau,yfau,zfau = makemesh_rect_source_onlydip(maxdep,model_master,surftrace_master[2],disct_z)
    #segment4
    p4,q4,r4,trired4,ang,xfau,yfau,zfau = makemesh_rect_source_onlydip(maxdep,model_master,surftrace_master[3],disct_z)
    #segment5
    p5,q5,r5,trired5,ang,xfau,yfau,zfau = makemesh_rect_source_onlydip(maxdep,model_master,surftrace_master[4],disct_z)
    #segment6
    p6,q6,r6,trired6,ang,xfau,yfau,zfau = makemesh_rect_source_onlydip(maxdep,model_master,surftrace_master[5],disct_z)
    #segment7
    p7,q7,r7,trired7,ang,xfau,yfau,zfau = makemesh_rect_source_onlydip(maxdep,model_master,surftrace_master[6],disct_z)
    #segment8
    p8,q8,r8,trired8,ang,xfau,yfau,zfau = makemesh_rect_source_onlydip(maxdep,model_master,surftrace_master[7],disct_z)
    #segment9
    #p9,q9,r9,trired9,ang,xfau,yfau,zfau = makemesh_rect_source_onlydip(maxdep,model_master,surftrace_master[8],disct_z)
    
    #discreting fault plane,for master trace
    #segment1
    p_s1,q_s1,r_s1,trired_s1,ang_s,xfault_s,yfault_s,zfault_s = makemesh_rect_source_onlydip(maxdep,model_slave,surftrace_slave[0],disct_z)

    #pdb.set_trace()

    #get ensemble of all segment
    pnew = np.vstack((p1,p2,p3,p4,p5,p6,p7,p8,p_s1))
    qnew = np.vstack((q1,q2,q3,q4,q5,q6,q7,q8,q_s1))
    rnew = np.vstack((r1,r2,r3,r4,r5,r6,r7,r8,r_s1))
    trirednew = np.vstack((\
        trired1,\
        trired2   + p1.shape[0],\
        trired3   + p2.shape[0] + p1.shape[0],\
        trired4   + p3.shape[0] + p2.shape[0] + p1.shape[0],\
        trired5   + p4.shape[0] + p3.shape[0] + p2.shape[0] + p1.shape[0],\
        trired6   + p5.shape[0] + p4.shape[0] + p3.shape[0] + p2.shape[0] + p1.shape[0],\
        trired7   + p6.shape[0] + p5.shape[0] + p4.shape[0] + p3.shape[0] + p2.shape[0] + p1.shape[0],\
        trired8   + p7.shape[0] + p6.shape[0] + p5.shape[0] + p4.shape[0] + p3.shape[0] + p2.shape[0] + p1.shape[0],\
        trired_s1   + p8.shape[0] + p7.shape[0] + p6.shape[0] + p5.shape[0] + p4.shape[0] + p3.shape[0] + p2.shape[0] + p1.shape[0]))
        #trired_s1 + p9.shape[0] + p8.shape[0] + p7.shape[0] + p6.shape[0] + p5.shape[0] + p4.shape[0] + p3.shape[0] + p2.shape[0] + p1.shape[0]))
    #pdb.set_trace()
    #trirednew need be adjusted at connected point
    #con_point 1
    #for i in range(0,disct_z+1):
    #    k = np.where(trirednew == i+p.shape[0])
    #    trirednew[k] = (disct_z+1)*(con_point -1)+i

    #Ascend data, InSAR
    InSARcoord1 = InSARasc[:,0:3]
    InSARvec1   = InSARasc[:,3:6]
    InSARlos1   = InSARasc[:,6]

    t1 = time.time()
    #pdb.set_trace()
    grn1,datavec1 = grn_func_InSAR_rect_ffi(InSARcoord1,InSARlos1,trirednew,pnew,qnew,rnew,rake,InSARvec1)
    print("greenfunction time taken(s): {}".format(time.time() - t1))

    #Descend data, InSAR
    InSARcoord2 = InSARdec[:,0:3]
    InSARvec2   = InSARdec[:,3:6]
    InSARlos2   = InSARdec[:,6]
    t1 = time.time()
    grn2,datavec2 = grn_func_InSAR_rect_ffi(InSARcoord2,InSARlos2,trirednew,pnew,qnew,rnew,rake,InSARvec2)
    print("greenfunction time taken(s): {}".format(time.time() - t1))

    #GPS
    t1 = time.time()
    grn3,datavec3 = grn_func_GPS_rect_ffi(subloc,subdisp,trirednew,pnew,qnew,rnew,rake)
    print("greenfunction time taken(s): {}".format(time.time() - t1))

    #laplacian regularization for two slip component
    L = musq*laplacian_rect(trirednew,pnew,qnew,rnew)
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))
    #pdb.set_trace()
    numpar = trirednew.shape[0]
    #lower and upper bounds for slip component parallel with rake
    LBslip_1 = np.zeros(numpar)
    UBslip_1 = np.ones(numpar)*10
    #lower and upper bounds for slip component perpendicular with rake
    LBslip_2 = np.ones(numpar)*(-4)
    UBslip_2 = np.ones(numpar)*4

    LBslip = np.hstack((LBslip_1,LBslip_2))
    UBslip = np.hstack((UBslip_1,UBslip_2))


    grn = np.vstack((grn1,grn2,grn3))
    datavec = np.vstack((datavec1,datavec2,datavec3))

    k      = np.where(np.isnan(grn))
    grn[k] = 0
    Amat = np.vstack([grn,laplac])
    Bmat = np.vstack([datavec,np.zeros((numpar*2,1))])#*2 means two slip components

    result = lsq_linear(Amat,Bmat.flatten(),bounds = (LBslip,UBslip),lsmr_tol='auto',verbose=0)
    slipvec = result.x
    return slipvec,pnew,qnew,rnew,trirednew




def lin_inv_mm_InSARlos_GPS(surftrace_master,model_master,surftrace_slave,model_slave,\
        maxdep,disct_z,InSARasc,InSARdec,subloc,subdisp,musq,rake):

    '''
    invert intersecting fault(one master and one master),with InSAR los data and GPS data
    '''
    from syn import grn_func_InSAR
    from syn import grn_func_GPS
    #from scipy.optimize import nnls
    from scipy.optimize import lsq_linear
    import numpy as np
    import pdb
    import time
    #discreting fault plane
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault_onlydip(maxdep,model_master,surftrace_master,disct_z)
    p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_masterfault_onlydip(maxdep,model_slave,surftrace_slave,disct_z)
    
    # pdb.set_trace()  # disabled for the public release

    #get ensemble of two faults
    pnew = np.vstack((p,p_s))
    qnew = np.vstack((q,q_s))
    rnew = np.vstack((r,r_s))
    trirednew = np.vstack((trired,trired_s + p.shape[0]))
    #pdb.set_trace()
    #trirednew need be adjusted at connected point
    #con_point 1
    #for i in range(0,disct_z+1):
    #    k = np.where(trirednew == i+p.shape[0])
    #    trirednew[k] = (disct_z+1)*(con_point -1)+i

    #Ascend data, InSAR
    InSARcoord1 = InSARasc[:,0:3]
    InSARvec1   = InSARasc[:,3:6]
    InSARlos1   = InSARasc[:,6]

    t1 = time.time()
    grn1,datavec1 = grn_func_InSAR(InSARcoord1,InSARlos1,trirednew,pnew,qnew,rnew,rake,InSARvec1)
    print("greenfunction time taken(s): {}".format(time.time() - t1))
    
    #Descend data, InSAR
    InSARcoord2 = InSARdec[:,0:3]
    InSARvec2   = InSARdec[:,3:6]
    InSARlos2   = InSARdec[:,6]
    t1 = time.time()
    grn2,datavec2 = grn_func_InSAR(InSARcoord2,InSARlos2,trirednew,pnew,qnew,rnew,rake,InSARvec2)
    print("greenfunction time taken(s): {}".format(time.time() - t1))

    #GPS
    t1 = time.time()
    grn3,datavec3 = grn_func_GPS(subloc,subdisp,trirednew,pnew,qnew,rnew,rake)
    print("greenfunction time taken(s): {}".format(time.time() - t1))

    #laplacian regularization for two slip component
    L = musq*laplacian(trirednew,pnew,qnew,rnew)
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))

    numpar = trirednew.shape[0]
    #lower and upper bounds for slip component parallel with rake
    LBslip_1 = np.zeros(numpar)
    UBslip_1 = np.ones(numpar)*10
    #lower and upper bounds for slip component perpendicular with rake
    LBslip_2 = np.ones(numpar)*(-4)
    UBslip_2 = np.ones(numpar)*4

    LBslip = np.hstack((LBslip_1,LBslip_2))
    UBslip = np.hstack((UBslip_1,UBslip_2))


    grn = np.vstack((grn1,grn2,grn3))
    datavec = np.vstack((datavec1,datavec2,datavec3))

    k      = np.where(np.isnan(grn))
    grn[k] = 0
    Amat = np.vstack([grn,laplac])
    Bmat = np.vstack([datavec,np.zeros((numpar*2,1))])#*2 means two slip components

    result = lsq_linear(Amat,Bmat.flatten(),bounds = (LBslip,UBslip),lsmr_tol='auto',verbose=0)
    slipvec = result.x
    return slipvec,pnew,qnew,rnew,trirednew



def lin_inv_mm_GPS(surftrace_master,model_master,surftrace_slave,model_slave,\
        maxdep,disct_z,subloc,subdisp,musq,rake):
    from syn import grn_func_GPS
    #from scipy.optimize import nnls
    from scipy.optimize import lsq_linear
    import numpy as np
    import pdb
    import time
    #discreting fault plane
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model_master,surftrace_master,disct_z)
    p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_masterfault_onlydip(maxdep,model_slave,surftrace_slave,disct_z)


    #get ensemble of two faults
    pnew = np.vstack((p,p_s))
    qnew = np.vstack((q,q_s))
    rnew = np.vstack((r,r_s))
    trirednew = np.vstack((trired,trired_s + p.shape[0]))

    t1 = time.time()
    grn1,datavec1 = grn_func_GPS(subloc,subdisp,trirednew,pnew,qnew,rnew,rake)
    print("greenfunction time taken(s): {}".format(time.time() - t1))

    #laplacian regularization for two slip component
    L = musq*laplacian(trirednew,pnew,qnew,rnew)
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))

    numpar = trirednew.shape[0]
    #lower and upper bounds for slip component parallel with rake
    LBslip_1 = np.zeros(numpar)
    UBslip_1 = np.ones(numpar)*10
    #lower and upper bounds for slip component perpendicular with rake
    LBslip_2 = np.ones(numpar)*(-3)
    UBslip_2 = np.ones(numpar)*3

    LBslip = np.hstack((LBslip_1,LBslip_2))
    UBslip = np.hstack((UBslip_1,UBslip_2))
    #set weight for e (1m), n(3m) and u(1m) directions
    numdata = subloc.shape[0]
    we = np.ones(numdata)/1
    We = we.reshape(numdata,1)

    wn = np.ones(numdata)/3
    Wn = wn.reshape(numdata,1)

    wu = np.ones(numdata)/1
    Wu = wu.reshape(numdata,1)

    W = np.vstack((We,Wn,Wu))

    grn     = W*grn1
    datavec = W*datavec1

    k      = np.where(np.isnan(grn))
    grn[k] = 0

    Amat = np.vstack([grn,laplac])
    Bmat = np.vstack([datavec,np.zeros((numpar*2,1))])#*2 means two slip components

    result = lsq_linear(Amat,Bmat.flatten(),bounds = (LBslip,UBslip),lsmr_tol='auto',verbose=0)
    slipvec = result.x
    return slipvec,pnew,qnew,rnew,trirednew



def lin_inv_GPS(surftrace_master,model_master,surftrace_slave,model_slave,\
        con_point,maxdep,disct_z,subloc,subdisp,musq,rake):

    from syn import grn_func_GPS
    #from scipy.optimize import nnls
    from scipy.optimize import lsq_linear
    import numpy as np
    import pdb
    import time

    #discreting fault plane
    p,q,r,trired,ang,xfau,yfau,zfau = makemesh_masterfault(maxdep,model_master,surftrace_master,disct_z)
    p_s,q_s,r_s,trired_s,ang_s,xfault_s,yfault_s,zfault_s = makemesh_slavefault(model_slave,surftrace_master,surftrace_slave,disct_z,xfau,yfau,zfau,con_point)

    #pdb.set_trace()
    #get ensemble of two faults
    pnew = np.vstack((p,p_s))
    qnew = np.vstack((q,q_s))
    rnew = np.vstack((r,r_s))
    trirednew = np.vstack((trired,trired_s + p.shape[0]))

    #trirednew need be adjusted at connected point
    #con_point 1
    for i in range(0,disct_z+1):
        k = np.where(trirednew == i+p.shape[0])
        trirednew[k] = (disct_z+1)*(con_point -1)+i
    #pdb.set_trace()
    t1 = time.time()
    grn1,datavec1 = grn_func_GPS(subloc,subdisp,trirednew,pnew,qnew,rnew,rake)
    print("greenfunction time taken(s): {}".format(time.time() - t1))

    #laplacian regularization for two slip component
    L = musq*laplacian(trirednew,pnew,qnew,rnew)
    P1 = np.hstack((L,np.zeros(L.shape)))
    P2 = np.hstack((np.zeros(L.shape),L))
    laplac = np.vstack((P1,P2))

    numpar = trirednew.shape[0]
    #lower and upper bounds for slip component parallel with rake
    LBslip_1 = np.zeros(numpar)
    UBslip_1 = np.ones(numpar)*10
    #lower and upper bounds for slip component perpendicular with rake
    LBslip_2 = np.ones(numpar)*(-1)
    UBslip_2 = np.ones(numpar)*1

    LBslip = np.hstack((LBslip_1,LBslip_2))
    UBslip = np.hstack((UBslip_1,UBslip_2))


    grn     = (1/0.01)*grn1
    datavec = (1/0.01)*datavec1

    k      = np.where(np.isnan(grn))
    grn[k] = 0
    
    Amat = np.vstack([grn,laplac])
    Bmat = np.vstack([datavec,np.zeros((numpar*2,1))])#*2 means two slip components

    result = lsq_linear(Amat,Bmat.flatten(),bounds = (LBslip,UBslip),lsmr_tol='auto',verbose=0)
    slipvec = result.x
    return slipvec,pnew,qnew,rnew,trirednew

'''
plot 3-D rectangular patches
'''
def plot_3D_slip_rect(p,q,r,trired,slipvec):
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from mpl_toolkits.mplot3d import Axes3D
    from numpy.matlib import repmat
    from matplotlib.patches import Polygon
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import pdb
    
    p_tri = np.zeros((trired.shape[0],trired.shape[1]))
    q_tri = np.zeros((trired.shape[0],trired.shape[1]))
    r_tri = np.zeros((trired.shape[0],trired.shape[1]))

    for i in range(trired.shape[0]):

        p_tri[i,0] = p[int(trired[i,0])]
        p_tri[i,1] = p[int(trired[i,1])]
        p_tri[i,2] = p[int(trired[i,2])]
        p_tri[i,3] = p[int(trired[i,3])]

        q_tri[i,0] = q[int(trired[i,0])]
        q_tri[i,1] = q[int(trired[i,1])]
        q_tri[i,2] = q[int(trired[i,2])]
        q_tri[i,3] = q[int(trired[i,3])]

        r_tri[i,0] = r[int(trired[i,0])]
        r_tri[i,1] = r[int(trired[i,1])]
        r_tri[i,2] = r[int(trired[i,2])]
        r_tri[i,3] = r[int(trired[i,3])]


    #convert 2D to 1D
    
    fig = plt.figure()
    ax1 = fig.add_subplot(111,projection='3d')
    maxslip = max(slipvec)
    numpar = len(trired)


    # pdb.set_trace()
    # print(plt.cm.plasma)
    for i in range(numpar):
        #ax1.plot_trisurf(p,q,r,triangles=trired[i],color=plt.cm.plasma(i))
        x = p_tri[i]
        y = q_tri[i]
        z = r_tri[i]
        
        #decomposed into two triangular patches
        x_tri1 = np.array([x[0],x[1],x[2]])
        y_tri1 = np.array([y[0],y[1],y[2]])
        z_tri1 = np.array([z[0],z[1],z[2]])

        x_tri2 = np.array([x[0],x[2],x[3]])
        y_tri2 = np.array([y[0],y[2],y[3]])
        z_tri2 = np.array([z[0],z[2],z[3]])

        #x = x.reshape(4,1)
        #y = y.reshape(4,1)
        #z = z.reshape(4,1)
        ax1.plot_trisurf(x_tri1,y_tri1,z_tri1,color=plt.cm.Reds(slipvec[i]/maxslip))
        ax1.plot_trisurf(x_tri2,y_tri2,z_tri2,color=plt.cm.Reds(slipvec[i]/maxslip))
        # ax1.plot_trisurf(x,y,z,color=plt.cm.Reds(slipvec[i]/maxslip))
    plt.title('maxslip='+str(maxslip)+'m')
    #C = colors
    #P.set_array(slip)
    #plt.colorbar() 
    plt.show()


'''
plot 3D triangular dislocation
'''
def plot_3D_slip(p,q,r,trired,slipvec):
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from mpl_toolkits.mplot3d import Axes3D
    from numpy.matlib import repmat 
    from matplotlib.patches import Polygon
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import pdb

    p_tri = np.zeros((trired.shape[0],trired.shape[1]))
    q_tri = np.zeros((trired.shape[0],trired.shape[1]))
    r_tri = np.zeros((trired.shape[0],trired.shape[1]))

    for i in range(trired.shape[0]):

        p_tri[i,0] = p[int(trired[i,0])]
        p_tri[i,1] = p[int(trired[i,1])]
        p_tri[i,2] = p[int(trired[i,2])]

        q_tri[i,0] = q[int(trired[i,0])]
        q_tri[i,1] = q[int(trired[i,1])]
        q_tri[i,2] = q[int(trired[i,2])]

        r_tri[i,0] = r[int(trired[i,0])]
        r_tri[i,1] = r[int(trired[i,1])]
        r_tri[i,2] = r[int(trired[i,2])]
    
    #convert 2D to 1D
    p = p.flatten()
    q = q.flatten()
    r = r.flatten()
    # pdb.set_trace()
    #print(p)
    #print(trired.shape)
    #triangulation = mtri.Triangulation(p,q,triangles=trired)
    

    fig = plt.figure()
    ax1 = fig.add_subplot(111,projection='3d')
    
    #zd = 13*np.random.random(100)
    #xd = 5*np.sin(zd)
    #yd = 5*np.cos(zd)

    #ax1.scatter3D(xd,yd,zd, cmap='Blues') #绘制散点图
    
    #ax1.scatter3D(p,q,r)
    maxslip = max(slipvec)
    #colors = np.hstack((slip,slip,slip))
    
    numpar = len(trired)
    #for i in range(numpar):
    #    poly = Poly3DCollection(np.hstack((p_tri,q_tri,r_tri)))
    #    ax1.add_collection3d(poly)
    print(plt.cm.plasma)
    for i in range(numpar): 
        #ax1.plot_trisurf(p,q,r,triangles=trired[i],color=plt.cm.plasma(i))
        ax1.plot_trisurf(p_tri[i],q_tri[i],r_tri[i],color=plt.cm.Reds(slipvec[i]/maxslip))
        #ax1.plot_trisurf(p_tri[i],q_tri[i],r_tri[i],color=0.5)
    plt.title('maxslip='+str(maxslip)+'m') 
    #C = colors
    #P.set_array(slip)
    #plt.colorbar() 
    plt.show()
