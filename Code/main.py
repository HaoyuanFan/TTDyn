#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Apr 13, 2024

Author: Hao Zeng

"""

"""
LOG

1. (20**/**/**) ***

"""

import numpy as np
import tt
import tt.ksl
from tt_operator import tt_electronic_operators, tt_electronic_vectors
from tt_operator import tt_MSH_Hamiltonian_zero, tt_MSH_Hamiltonian_zero_Bogoliubov, tt_MSH_Hamiltonian_int_Condon


def add_rank(y0, rank, amp=1e-100):
    n = y0.n
    r = y0.r
    radd = np.array([1] + (len(n)-1)*[rank] + [1])
    if r[1] + radd[1] > n[0]:
        radd[1] = n[0] - r[1]
    if r[-2] + radd[-2] > n[-1]:
        radd[-2] = n[-1] - r[-2]
    tt_rand = tt.rand(n=n, r=radd) * amp
    y_new = y0 + tt_rand
    return y_new

if __name__ == "__main__":

    nstates = 3
    qmodes = 10
    occ = 10
    beta = 1
    ini_state = 0

    tau = 0.1
    #nsc = 1000
    nsc = 1
    mrk = 10
    mrk_step = 5
    tau_step = 2
    tol = 0.001
    tau_check = 20
    reduced_tol = tol/nsc

    eelec = [[1.0,  1.0, 1.0],
             [1.0, -1.0, 1.0],
             [1.0,  1.0, 0.0]]
    eelec = np.array(eelec)

    omega = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
    omega = np.array(omega)
    
    gik = [[ 0.1,  0.1,  0.1,  0.1,  0.1,  0.1,  0.1,  0.1,  0.1,  0.1],
           [-0.1, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1],
           [ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]]
    gik = np.array(gik)

    occ = qmodes*[occ]

    print("preparing H")
    H = tt_MSH_Hamiltonian_zero_Bogoliubov(nstates=nstates,
                                           qmodes=qmodes,
                                           vertical_shift=np.diag(eelec),
                                           omega=omega,
                                           gik=gik,
                                           occ=occ,
                                           beta=beta)

    H = H + tt_MSH_Hamiltonian_int_Condon(nstates=nstates,
                                          qmodes=2*qmodes,
                                          coupling_matrix=eelec,
                                          occ=occ+occ)

    H = H.round(1e-14)
    print(H)
    
    tt_vec_States = tt_electronic_vectors(nstates=nstates)
    tt_mat_States = tt_electronic_operators(nstates=nstates)
    
    # Build initial ground state
    gs=np.zeros((occ[0]))
    gs[0]=1.
    tt_gs=tt.tensor(gs)
    tt_psi0=tt_vec_States[ini_state] # revise for initiini_statel state
    tt_flag=tt_psi0
    for k in range(2*qmodes):#double space formation
        tt_psi0=tt.kron(tt_psi0,tt_gs)

    # for mrk convergence
    y0 = tt_psi0.copy()
    y1 = tt_psi0.copy()
    # add noise
    y0 = add_rank(y0, mrk-1)
    y1 = add_rank(y0, mrk_step)
    mrk0 = mrk
    mrk1 = mrk + mrk_step
    # for tau convergence
    y2 = y0.copy()
    y3 = y1.copy()
    mrk2 = mrk0
    mrk3 = mrk1


    # RDM
    tt_rho00 = tt.kron(tt_mat_States[0,0], tt.eye(occ+occ))
    # start propagation
    A = -1j * H

    print_format = ">>> time: {:6.3f}, rho00re (tau={}, mrk={}): {:20.18f}, rho00re (tau={}, mrk={}): {:20.18f}, rho00re (tau={}, mrk={}): {:20.18f}, rho00re (tau={}, mrk={}): {:20.18f}".format
    t = 0
    nt0 = 1
    nt1 = tau_step
    tau0 = tau / nt0
    tau1 = tau / nt1
    print(print_format(t, 
                       tau0, mrk0, tt.dot(y0, tt.matvec(tt_rho00, y0)).real, 
                       tau0, mrk1, tt.dot(y1, tt.matvec(tt_rho00, y1)).real, 
                       tau1, mrk2, tt.dot(y2, tt.matvec(tt_rho00, y2)).real, 
                       tau0, mrk3, tt.dot(y3, tt.matvec(tt_rho00, y3)).real))
    for i in range(1, nsc+1):
        t = i*tau
        tau0 = tau / nt0
        tau1 = tau / nt1
        for j in range(nt0):
            y0 = tt.ksl.ksl(A, y0, tau0)
            y1 = tt.ksl.ksl(A, y1, tau0)
        rho0 = tt.dot(y0, tt.matvec(tt_rho00, y0)).real
        rho1 = tt.dot(y1, tt.matvec(tt_rho00, y1)).real
        for j in range(nt1):
            y2 = tt.ksl.ksl(A, y0, tau1)
            y3 = tt.ksl.ksl(A, y1, tau1)
        rho2 = tt.dot(y2, tt.matvec(tt_rho00, y2)).real
        rho3 = tt.dot(y3, tt.matvec(tt_rho00, y3)).real
        if abs(rho0 - rho1) > i*reduced_tol:
            y0 = y1.copy()
            y1 = add_rank(y1, mrk_step)
            mrk0 += mrk_step
            mrk1 += mrk_step
            print(f"[!] max rank is raised to ({mrk0}, {mrk1}, {mrk2}, {mrk3})")
        if abs(rho2 - rho3) > i*reduced_tol:
            y2 = y3.copy()
            y3 = add_rank(y3, mrk_step)
            mrk2 += mrk_step
            mrk3 += mrk_step
            print(f"[!] max rank is raised to ({mrk0}, {mrk1}, {mrk2}, {mrk3})")
        if (i % tau_check) == 0:
            if abs(rho1-rho3) > i*reduced_tol:
                nt0 = nt1
                nt1 = nt1 * tau_step
                y0 = y2.copy()
                y1 = y3.copy()
                mrk0, mrk1 = mrk2, mrk3
                print(f"[!] tau is decreased to ({tau1}, {tau1/tau_step})")
        print(print_format(t, 
              tau0, mrk0, rho0, 
              tau0, mrk1, rho1, 
              tau1, mrk2, rho2, 
              tau0, mrk3, rho3))
        
        

