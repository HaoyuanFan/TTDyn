#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Apr 15, 2024

Author: Hao Zeng

"""

"""
LOG

1. (20**/**/**) ***

"""


import numpy as np
import pickle
import tt
import tt.ksl

from tt_operator import tt_electronic_operators, tt_electronic_vectors
from tt_operator import tt_MSH_Condon, tt_MSH_Condon_Bogoliubov
from spectral_density import Ohmic, Ohmic_GQME, Ohmic_MSH, Ohmic_GQME_MSH

import sys
import os
import logging
import time
from parameter_tool import load_json, parameters

sys.setrecursionlimit(1000)

# unit conversion
au = 1.                       # 3.00166*10**(-4)
cmn1toau = 4.5563353e-6       # Conversion of wavenumbers to atomic units
au2ps = 0.00002418884254      # Conversion of attoseconds to atomic units
J2au = 2.2937104486906e+17    # Conversion of Joules to atomic units
kB = 1.308649e-23             # Boltzmann's constant, in J/K

def add_rank(y0:tt.vector, rank:int, amp:float=1e-10):
    n = y0.n
    r = y0.r
    radd = np.array([1] + (len(n)-1)*[rank] + [1])
    if r[1] + radd[1] > n[0]-1:
        radd[1] = max(0, n[0] - r[1])
    if r[-2] + radd[-2] > n[-1]-1:
        radd[-2] = max(0, n[-1] - r[-2])
    tt_rand = tt.rand(n=n, r=radd)
    wxw = tt_rand.to_list(tt_rand)
    for i in range(len(n)):
        wxw[i] = wxw[i]*amp
    tt_rand = tt_rand.from_list(wxw)
    y_new = y0 + tt_rand * amp
    return y_new

def read(param:parameters, key:str, default=None, dtype=None):
    if default == None:
        assert key in param.data
        out = param(key)
    else:
        if key in param.data:
            out = param(key)
        else:
            out = default
    if dtype != None:
        assert isinstance(out, dtype)
    return out

def create_outFile(path:str, header_list:list):
    with open(path, "w") as outFile:
        header = ",".join(header_list)
        outFile.write(header+"\n")
    return

def write_outFile(path, value_list:list, float_precision=20):
    with open(path, "a") as outFile:
        data_format = ("{:.%df}"%float_precision).format
        value = list(map(data_format, value_list))
        value = ",".join(value)
        outFile.write(value+"\n")
    return

#def write_logFile(path, line, end="\n"):
#    with open(path, "a") as f:
#        f.write(line+end)
#    return

class suppress_stdout_stderr(object):
    '''
    A context manager for doing a "deep suppression" of stdout and stderr in
    Python, i.e. will suppress all print, even if the print originates in a
    compiled C/Fortran sub-function.
       This will not suppress raised exceptions, since exceptions are printed
    to stderr just before a script exits, and after the context manager has
    exited (at least, I think that is why it lets exceptions through).

    '''
    def __init__(self):
        # Open a pair of null files
        self.null_fds = [os.open(os.devnull, os.O_RDWR) for x in range(2)]
        # Save the actual stdout (1) and stderr (2) file descriptors.
        self.save_fds = (os.dup(1), os.dup(2))

    def __enter__(self):
        # Assign the null pointers to stdout and stderr.
        os.dup2(self.null_fds[0], 1)
        os.dup2(self.null_fds[1], 2)

    def __exit__(self, *_):
        # Re-assign the real stdout/stderr back to (1) and (2)
        os.dup2(self.save_fds[0], 1)
        os.dup2(self.save_fds[1], 2)
        # Close the null files
        os.close(self.null_fds[0])
        os.close(self.null_fds[1])
    

if __name__ == "__main__":

    path_param = sys.argv[1]
    # load parameters
    param = load_json(path_param)
    # print the parameters
    # jobname
    print(f">>> Read parameter file: {os.path.abspath(path_param)}")
    param.show()
    
    
    """ 
        Parameters for Physical System
    """
    # recover from file
    recover = read(param, "recover", default=False, dtype=(bool, str))
    chk_freq = read(param, "chk_freq", default=10, dtype=int)
    if not (recover is False):
        with open(recover, "rb") as f:
            recover_data = pickle.load(f)
        if_recover = True
        print(f">>> Recover from file: {os.path.abspath(recover)}")
        recover_param = parameters(recover_data["param"])
        recover_param.show()
        print(f">>> Please check the differences between your parameters:")
        for index in param.data.keys():
            if index in recover_param.data:
                if param.data[index] != recover_param.data[index]:
                    print(f"[!] \"{index}\":\t***{param.data[index]}*** vs ***{recover_param.data[index]}***")
            else:
                print(f"[!] \"{index}\":\t***{param.data[index]}*** vs ***None***")
        for index in recover_param.data.keys():
            if index not in param.data:
                print(f"[!] \"{index}\":\t***None*** vs ***{recover_param.data[index]}***")
    else:
        if_recover = False
    

    nstates = read(param, "nstates", dtype=int)     # number of surfaces
    qmodes = read(param, "qmodes", dtype=int)       # number of quantum bath modes

    # maximum occupation number; low for harmonic systems
    occ = read(param, "occ", dtype=int)
    occ = qmodes*[occ]

    # temperature in atomic units
    if "kT" in param.data: kT = read(param, "kT", dtype=(float, int))             
    elif "beta" in param.data: kT = 1.0 / read(param, "beta", dtype=(float, int))
    else: kT = 0.0
    assert kT >= 0.0

    # initial electronic state: 0,1,2,...
    ini_state = read(param, "ini_state", dtype=(int, list, tuple))                     
    if isinstance(ini_state, int):
        assert ini_state < nstates, f"Given Index for Initial State is Out of Range: {ini_state}, required: 0-{nstates-1}"
        tmp = nstates*[0]
        tmp[ini_state] = 1
        ini_state = np.array(tmp, dtype=np.complex128)
    elif isinstance(ini_state, list):
        assert len(ini_state) == nstates, f"Input for \'ini_state\' should be of length as \'nstates\'. Your input len: {len(ini_state)}, required len: {nstates}"
        # check noramlization
        ini_state = np.array(list(map(lambda x: complex(x[0], x[1]), ini_state)), dtype=np.complex128)
        ini_state = ini_state / np.linalg.norm(ini_state)
    print(f">>> Initial states are noramlized to {ini_state}")

    # electronic matrix
    eelec = np.array(read(param, "eelec", dtype=(list, tuple)))
    assert eelec.shape == (nstates, nstates), f"Incorrect Shape for Electronic Energies: {eelec.shape}, required: {(nstates, nstates)}"

    # bath mode frequencies
    bath = read(param, "bath", default="None", dtype=str)  # automatically generate bath modes and displacement
    if bath == "None":
        omega = read(param, "freq", dtype=(list, tuple))
    elif bath == "Ohmic_GQME":
        if nstates == 2:
            eta = read(param, "eta", dtype=(int, float))
            omega_c = read(param, "omega_c", dtype=(int, float))
            omega_max = read(param, "omega_max", dtype=(int, float))
            omega, ck = Ohmic_GQME(N=qmodes, eta=eta, omega_c=omega_c, omega_max=omega_max)
            ck = np.array(ck)
        elif nstates >= 3:
            N = qmodes
            qmodes = (nstates - 1) * qmodes
            occ = (nstates - 1) * occ
            Er = read(param, "Er", dtype=(tuple, list))
            omega_c = read(param, "omega_c", dtype=(int, float))
            omega_max = read(param, "omega_max", dtype=(int, float))
            omega, S = Ohmic_GQME_MSH(N=N, nstates=nstates, Er=Er, omega_c=omega_c, omega_max=omega_max)
            param.data["shift"] = S
    elif bath == "Ohmic":
        if nstates == 2:
            eta = read(param, "eta", dtype=(int, float))
            omega_c = read(param, "omega_c", dtype=(int, float))
            omega, ck = Ohmic(N=qmodes, eta=eta, omega_c=omega_c)
            ck = np.array(ck)
        elif nstates >= 3:
            N = qmodes
            qmodes = (nstates - 1) * qmodes
            occ = (nstates - 1) * occ
            Er = read(param, "Er", dtype=(tuple, list))
            omega_c = read(param, "omega_c", dtype=(int, float))
            omega, S = Ohmic_MSH(N=N, nstates=nstates, Er=Er, omega_c=omega_c)
            param.data["shift"] = S
    else:
        raise IndexError(f"Bath Type of \"{bath}\" Is Not Supported")

    omega = np.array(omega)
    assert len(omega) == qmodes, "Not Enough Frequencies for All The Modes"

    # gik, shift for qmode (k) on PES (i)
    if "shift" in param.data:
        print(">>> Use <shift> as input")
        Sk = np.array(read(param, "shift", dtype=(list, tuple)))
        assert Sk.shape == (nstates, qmodes), f"Incorrect Shape for Linear Electron-phonon Coupling Constants: {Sk.shape}, required: {(nstates, qmodes)}"
        ck = np.zeros(Sk.shape)
        for f in range(nstates):
            sum_Sk2_f = 0
            for k in range(qmodes):
                ck[f, k] = omega[k]**2 * Sk[f, k]
                sum_Sk2_f += 0.5 * omega[k]**2 * Sk[f, k]**2
            eelec[f, f] += sum_Sk2_f
    elif "ck" in param.data:
        print(">>> Use <ck> as input")
        ck = np.array(read(param, "ck", dtype=(list, tuple)))
    else:
        pass
    
    assert ck.shape == (nstates, qmodes), f"Incorrect Shape for Linear Electron-phonon Coupling Constants: {ck.shape}, required: {(nstates, qmodes)}"
    
    gik = np.zeros((nstates, qmodes))                           # ck in occupation number representation
    for f in range(nstates):
        for i in range(qmodes):
            gik[f, i] = -ck[f, i]/np.sqrt(2*omega[i])           # Transfer ck to occ. num. representation

    """ 
        Parameters for Numerical Simulation
    """

    # cpu
    #n_cpu = read(param, "n_cpu", default=16, dtype=int)
    #cpu_count = multiprocessing.cpu_count()
    #n_cpu = min(cpu_count, n_cpu)
    jobname = read(param, "jobname", dtype=str)
    path_outFile = f"{jobname}.RDM.csv"
    path_chkFile = f"{jobname}.chk"

    tau = read(param, "tau", dtype=(float, int))                       # propagation time step
    nsc = read(param, "nsc", dtype=int)                         # number of propagation steps
    mrk = read(param, "mrk", dtype=int)                         # max rank for ksl propagation (for auto, mrk is initial value)
    mode = read(param, "mode", default="normal", dtype=str)     # mode of simulation: auto/normal
    eps = read(param, "eps", default=1e-100, dtype=float)
    
    # if mode is auto, read parameters for auto
    if mode == "auto":
        mrk_step = read(param, "mrk_step", default=5, dtype=int)
        tau_step = read(param, "tau_step", default=2, dtype=int)
        tol = read(param, "tol", default=0.001, dtype=float)
        tau_check = read(param, "tau_check", default=20, dtype=int)
        reduced_tol = tol/nsc
    else: mode = "normal"

    save_style = read(param, "save_style", default="Hao", dtype=str)

    """
        Construct Hamiltonian
    """
    
    # prepare Hamiltonian
    print(">>> Preparing Hamiltonian")
    # TT-KSL
    if kT == 0.0:
        memory_approx = (16 * qmodes**3 * occ[0]**2) / (1024**3)
        print(f">>> Use TT-KSL, mem. approx. {memory_approx:.5f} GB")
        DOFn = qmodes
        H = tt_MSH_Condon(nstates=nstates,
                          qmodes=qmodes,
                          He=eelec,
                          omega=omega,
                          gik=gik,
                          occ=occ,
                          eps=eps)

        H = H.round(eps)
        OCC = np.array(occ)
    # TT-TFD
    else:
        memory_approx = (16 * (2*qmodes)**3 * occ[0]**2) / (1024**3)
        print(f">>> Use TT-TFD, mem. approx. {memory_approx:.5f} GB")
        beta = 1.0 / kT
        DOFn = 2*qmodes
        H = tt_MSH_Condon_Bogoliubov(nstates=nstates,
                                     qmodes=qmodes,
                                     He=eelec,
                                     omega=omega,
                                     gik=gik,
                                     occ=occ,
                                     beta=beta,
                                     eps=eps)
        OCC = np.array(occ + occ)

    tt_vec_States = tt_electronic_vectors(nstates=nstates)      # vectors for electronic states
    tt_mat_States = tt_electronic_operators(nstates=nstates)    # operators for electronic states
    
    """
        Build initial ground state
    """
    if not if_recover:
        tt_psi0 = tt.vector(ini_state)
        for k in range(DOFn):
            gs = np.zeros((OCC[k]), dtype=np.complex128)
            gs[0] = 1.0
            tt_gs = tt.vector(gs)
            tt_psi0 = tt.kron(tt_psi0, tt_gs)

    """
        Build Observable Operators
    """
    
    label_observables= []   # element: str
    list_observables = []   # element: tuple (tt_operator, post_function)
    # RDM
    if save_style == "QCDyn":
        format_RDM_real = "rho{}{}re".format
        format_RDM_imag = "rho{}{}im".format
    else:
        format_RDM_real = "sigma_{}_{}_real".format
        format_RDM_imag = "sigma_{}_{}_imag".format
    tt_rho = np.zeros((nstates, nstates), dtype=object)
    for i in range(nstates):
        for j in range(nstates):
            tt_rho[i, j] = tt.kron(tt_mat_States[i, j], tt.eye(n=OCC))
            label_observables.append(format_RDM_real(i, j))
            label_observables.append(format_RDM_imag(i, j))
            list_observables.append((tt_rho[i, j], lambda x: x.real))
            list_observables.append((tt_rho[i, j], lambda x: x.imag))

    def save(path:str, t:float, y:tt.vector):
        global label_observables, list_observables
        if t == 0.0:
            create_outFile(path, ["time"]+label_observables)
        values = [t]
        for j in range(len(label_observables)):
            values.append(list_observables[j][1](tt.dot(tt.matvec(list_observables[j][0], y), y)))
        write_outFile(path, values)

    """
        Start propagation
    """
    # construct propagator as H, in order to save memory
    H = -1j * H
    #print(">>> tt.matrix of Hamiltonian:", H)

    # propagation start time
    tp0 = time.time()
    if mode == "normal":
        print(">>> Start Normal Propagation")
        if not if_recover:
            y = tt_psi0.copy()
            y = add_rank(y, mrk-1)
        else:
            y = recover_data["y"]
        #print(y)
        # time step 0
        print_format = (">>> time: {:6.5f}/%6.5f, runtime: {:10.2f} seconds"%(nsc*tau)).format
        if not if_recover:
            t = 0.0
            print(print_format(t, time.time()-tp0))
            save(path_outFile, t, y)
        else:
            t = recover_data["t"]
            print(print_format(t, time.time()-tp0))
        
        def save_chk(path):
            #global param, mode, t
            chk_data = {}
            chk_data["param"] = param.data.copy()
            chk_data["t"] = t
            #global y
            chk_data["y"] = y.copy()
            with open(path, "wb") as chkFile:
                pickle.dump(chk_data, chkFile, -1)
                print(f">>> Save checkpoint file to {os.path.abspath(path)}")
            return

        # time step 1 ~ nsc
        for i in range(int(t/tau)+1, nsc+1):
            # time
            t += tau
            with suppress_stdout_stderr():
                y = tt.ksl.ksl(H, y, tau)
            # print
            print(print_format(t, time.time()-tp0))
            # save
            save(path_outFile, t, y)
            if i % chk_freq == 0:
                save_chk(path_chkFile)
        
    

    # auto-convergence with adaptive approach
    elif mode == "auto":
        print(">>> Start Auto Converging")

        if tau_step == 1:
            flag_tau = False
        else:
            flag_tau = True

        if not if_recover:
            # for mrk convergence
            y0 = tt_psi0.copy()
            y1 = tt_psi0.copy()
            # add noise
            y0 = add_rank(y0, mrk-1)
            y1 = add_rank(y0, mrk_step)
            mrk0 = mrk
            mrk1 = mrk + mrk_step
        else:
            # for mrk convergence
            y0 = recover_data["y0"]
            y1 = recover_data["y1"]
            mrk0 = recover_data["mrk0"]
            mrk1 = recover_data["mrk1"]

        if flag_tau:
            if not if_recover:
                # for tau convergence
                y2 = y0.copy()
                y3 = y1.copy()
                mrk2 = mrk0
                mrk3 = mrk1
            else:
                # for tau convergence
                y2 = recover_data["y2"]
                y3 = recover_data["y3"]
                mrk2 = recover_data["mrk2"]
                mrk3 = recover_data["mrk3"]

        tt_rho00 = tt_rho[0, 0]

        # time step 0
        if flag_tau:
            print_format = (">>> time: {:6.5f}/%6.5f, rho00re (tau={}, mrk={}): {:20.18f}, rho00re (tau={}, mrk={}): {:20.18f}, rho00re (tau={}, mrk={}): {:20.18f}, rho00re (tau={}, mrk={}): {:20.18f}, runtime: {:10.2f} seconds"%(nsc*tau)).format
        else:
            print_format = (">>> time: {:6.5f}/%6.5f, rho00re (tau={}, mrk={}): {:20.18f}, rho00re (tau={}, mrk={}): {:20.18f}, runtime: {:10.2f} seconds"%(nsc*tau)).format
        
        if not if_recover:
            t = 0.0
        else:
            t = recover_data["t"]
        
        if not if_recover:
            nt0 = 1
            tau0 = tau / nt0
            if flag_tau:
                nt1 = tau_step
                tau1 = tau / nt1
        else:
            nt0 = recover_data["nt0"]
            tau0 = tau / nt0
            if flag_tau:
                nt1 = recover_data["nt1"]
                tau1 = tau / nt1

        if flag_tau:
            print(print_format(t, 
                           tau0, mrk0, tt.dot(tt.matvec(tt_rho00, y0), y0).real, 
                           tau0, mrk1, tt.dot(tt.matvec(tt_rho00, y1), y1).real, 
                           tau1, mrk2, tt.dot(tt.matvec(tt_rho00, y2), y2).real, 
                           tau0, mrk3, tt.dot(tt.matvec(tt_rho00, y3), y3).real,
                           time.time()-tp0))
        else:
            print(print_format(t, 
                           tau0, mrk0, tt.dot(tt.matvec(tt_rho00, y0), y0).real, 
                           tau0, mrk1, tt.dot(tt.matvec(tt_rho00, y1), y1).real,
                           time.time()-tp0))
        if not if_recover:
            save(path_outFile, t, y0)

        def save_chk(path):
            #global param, mode, t
            chk_data = {}
            chk_data["param"] = param.data.copy()
            chk_data["t"] = t
            #global flag_tau
            if not flag_tau:
                #global y0, y1, mrk0, mrk1, nt0
                chk_data["y0"] = y0.copy()
                chk_data["y1"] = y1.copy()
                chk_data["mrk0"] = mrk0
                chk_data["mrk1"] = mrk1
                chk_data["nt0"] = nt0
            else:
                #global y0, y1, mrk0, mrk1, nt0
                #global y2, y3, mrk2, mrk3, nt1
                chk_data["y0"] = y0.copy()
                chk_data["y1"] = y1.copy()
                chk_data["mrk0"] = mrk0
                chk_data["mrk1"] = mrk1
                chk_data["nt0"] = nt0
                chk_data["y2"] = y2.copy()
                chk_data["y3"] = y3.copy()
                chk_data["mrk2"] = mrk2
                chk_data["mrk3"] = mrk3
                chk_data["nt1"] = nt1
            with open(path, "wb") as chkFile:
                pickle.dump(chk_data, chkFile, -1)
                print(f">>> Save checkpoint file to {os.path.abspath(path)}")
            return
    
        # time step 1 ~ nsc
        for i in range(int(t/tau)+1, nsc+1):
            # time
            t = i*tau
            # time step length
            tau0 = tau / nt0
            if flag_tau:
                tau1 = tau / nt1
            with suppress_stdout_stderr():
                for j in range(nt0):
                    y0 = tt.ksl.ksl(H, y0, tau0)
                    y1 = tt.ksl.ksl(H, y1, tau0)
                if flag_tau:
                    for j in range(nt1):
                        y2 = tt.ksl.ksl(H, y2, tau1)
                        y3 = tt.ksl.ksl(H, y3, tau1)
            rho0 = tt.dot(tt.matvec(tt_rho00, y0), y0).real
            rho1 = tt.dot(tt.matvec(tt_rho00, y1), y1).real
            if flag_tau:
                rho2 = tt.dot(tt.matvec(tt_rho00, y2), y2).real
                rho3 = tt.dot(tt.matvec(tt_rho00, y3), y3).real
            # print
            if flag_tau:
                print(print_format(t, 
                  tau0, mrk0, rho0, 
                  tau0, mrk1, rho1, 
                  tau1, mrk2, rho2, 
                  tau1, mrk3, rho3,
                  time.time()-tp0))
            else:
                print(print_format(t, 
                  tau0, mrk0, rho0, 
                  tau0, mrk1, rho1,
                  time.time()-tp0))
                
            # check mrk convergence
            if abs(rho0 - rho1) > i*reduced_tol:
                y0 = y1.copy()
                y1 = add_rank(y1, mrk_step)
                mrk0 += mrk_step
                mrk1 += mrk_step
                print(f"[!] max rank is raised to (mrk0={mrk0}, mrk1={mrk1})")
            if flag_tau:
                if abs(rho2 - rho3) > i*reduced_tol:
                    y2 = y3.copy()
                    y3 = add_rank(y3, mrk_step)
                    mrk2 += mrk_step
                    mrk3 += mrk_step
                    print(f"[!] max rank is raised to (mrk2={mrk2}, mrk3={mrk3})")
            
                # check tau convergence
                if (i % tau_check) == 0:
                    if abs(rho1-rho3) > i*reduced_tol:
                        nt0 = nt1
                        nt1 = nt1 * tau_step
                        y0 = y2.copy()
                        y1 = y3.copy()
                        mrk0, mrk1 = mrk2, mrk3
                        print(f"[!] tau is decreased to ({tau1}, {tau1/tau_step})")
            # save
            save(path_outFile, t, y1)
        
            if i % chk_freq == 0:
                save_chk(path_chkFile)
        
    print(">>> Normal Termination")
    #os.close(log_fd)
    #pool.close()
    #pool.join()
        

