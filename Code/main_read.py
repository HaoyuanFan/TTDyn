#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Apr 15, 2024

Author: Hao Zeng

"""

"""
LOG

1. (2025/03/20) replace the <parameter> with <dict> and also add TCF output (autocorrelation function C(t) is only one supported)

2. (2025/04/10) try to add full TFD for both electronic and nuclear DOFs. (seems to work well, tests are at /gpfsnyu/xspace/projects/TT-dyn/Tests/fullTFD)

3. (2025/04/10) revise the method to add rank, add a all-zeros tt instead of small noise.

4. (2025/05/09) add function for 1TCF of electronic dipole operator. (only add for "normal" mode)

5. (2025/07/16) try adding function for generating 3rd-oreder response function. (only add for "normal" mode)

6. (2025/08/02) revise the auto mode to use population of initial state (most populated if mixed w.f. is given) for checking and adopt the most expensive psi to avoid jumping.

7. (2025/08/05) revise the saving process of chkpoint file, firstly saved to <filename>.chk.tmp and then replace the <filename>.chk with the tmp file to avoid disk problem.
"""


import numpy as np
import pickle
import tt
import tt.ksl

from tt_operator import tt_electronic_operators, tt_electronic_vectors, tt_electronic_operators_fullTFD, tt_electronic_vectors_fullTFD
from tt_operator import tt_MSH_Condon, tt_MSH_Condon_Bogoliubov, tt_MSH_Condon_Bogoliubov_fullTFD
from spectral_density import Ohmic, Ohmic_GQME, Ohmic_MSH, Ohmic_GQME_MSH

import sys
import os
import logging
import time
#from parameter_tool import load_json, parameters
import read_param as read_param

sys.setrecursionlimit(1000)

# unit conversion
au = 1.                       # 3.00166*10**(-4)
cmn1toau = 4.5563353e-6       # Conversion of wavenumbers to atomic units
au2ps = 0.00002418884254      # Conversion of attoseconds to atomic units
J2au = 2.2937104486906e+17    # Conversion of Joules to atomic units
kB = 1.308649e-23             # Boltzmann's constant, in J/K

def add_rank(y0:tt.vector, rank:int, amp:float=0):
    n = y0.n
    r = y0.r
    radd = np.array([1] + (len(n)-1)*[rank] + [1])
    if r[1] + radd[1] > n[0]-1:
        radd[1] = max(0, n[0] - r[1])
    if r[-2] + radd[-2] > n[-1]-1:
        radd[-2] = max(0, n[-1] - r[-2])
    tt_rand = tt.rand(n=n, r=radd)
    """
    wxw = tt_rand.to_list(tt_rand)
    for i in range(len(n)):
        wxw[i] = wxw[i]*amp
    tt_rand = tt_rand.from_list(wxw)
    """
    y_new = y0 + tt_rand * amp
    return y_new

"""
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
"""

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
    param = read_param.load(path_param)
    # print the parameters
    # jobname
    print(f">>> Read parameter file: {os.path.abspath(path_param)}")
    #param.show()
    
    
    """ 
        Parameters for Physical System
    """
    # recover from file
    recover = read_param.read(param, "recover", default=False, dtype=(bool, str), ifprint=True)
    chk_freq = read_param.read(param, "chk_freq", default=10, dtype=int, ifprint=True)
    if not (recover is False):
        with open(recover, "rb") as f:
            recover_data = pickle.load(f)
        if_recover = True
        print(f">>> Recover from file: {os.path.abspath(recover)}")
        recover_param = recover_data["param"]
        read_param.Print(recover_param)
        print(f">>> Please check the differences between your parameters:")
        for index in param.keys():
            if index in recover_param:
                if param[index] != recover_param[index]:
                    print(f"[!] \"{index}\":\t***{param[index]}*** vs ***{recover_param[index]}***")
            else:
                print(f"[!] \"{index}\":\t***{param[index]}*** vs ***None***")
        for index in recover_param.keys():
            if index not in param:
                print(f"[!] \"{index}\":\t***None*** vs ***{recover_param[index]}***")
    else:
        if_recover = False
    

    nstates = read_param.read(param, "nstates", dtype=int, ifprint=True)     # number of surfaces
    qmodes = read_param.read(param, "qmodes", dtype=int, ifprint=True)       # number of quantum bath modes

    # maximum occupation number; low for harmonic systems
    occ = read_param.read(param, "occ", dtype=int)
    occ = qmodes*[occ]

    # temperature in atomic units             
    if "beta" in param: kT = 1.0 / read_param.read(param, "beta", dtype=(float, int), ifprint=True)
    else: kT = read_param.read(param, "kT", default=0.0, dtype=(float, int), ifprint=True)
    assert kT >= 0.0

    # initial electronic state: 0,1,2,...
    ini_state = read_param.read(param, "ini_state", dtype=(int, list, tuple), ifprint=True)                     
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
    eelec = np.array(read_param.read(param, "eelec", dtype=(list, tuple), ifprint=True))
    assert eelec.shape == (nstates, nstates), f"Incorrect Shape for Electronic Energies: {eelec.shape}, required: {(nstates, nstates)}"

    # bath mode frequencies
    bath = read_param.read(param, "bath", default="None", dtype=str, ifprint=True)  # automatically generate bath modes and displacement
    if bath == "None":
        omega = read_param.read(param, "freq", dtype=(list, tuple), ifprint=True)
    elif bath == "Ohmic_GQME":
        if (nstates == 2) and ("eta" in param):
            eta = read_param.read(param, "eta", dtype=(int, float), ifprint=True)
            omega_c = read_param.read(param, "omega_c", dtype=(int, float), ifprint=True)
            omega_max = read_param.read(param, "omega_max", dtype=(int, float), ifprint=True)
            omega, ck = Ohmic_GQME(N=qmodes, eta=eta, omega_c=omega_c, omega_max=omega_max)
            ck = np.array(ck)
        else:
            N = qmodes
            qmodes = (nstates - 1) * qmodes
            occ = (nstates - 1) * occ
            Er = read_param.read(param, "Er", dtype=(tuple, list), ifprint=True)
            omega_c = read_param.read(param, "omega_c", dtype=(int, float), ifprint=True)
            omega_max = read_param.read(param, "omega_max", dtype=(int, float), ifprint=True)
            omega, S = Ohmic_GQME_MSH(N=N, nstates=nstates, Er=Er, omega_c=omega_c, omega_max=omega_max)
            param["shift"] = S
    elif bath == "Ohmic":
        if (nstates == 2) and ("eta" in param):
            eta = read_param.read(param, "eta", dtype=(int, float), ifprint=True)
            omega_c = read_param.read(param, "omega_c", dtype=(int, float), ifprint=True)
            omega, ck = Ohmic(N=qmodes, eta=eta, omega_c=omega_c)
            ck = np.array(ck)
        else:
            N = qmodes
            qmodes = (nstates - 1) * qmodes
            occ = (nstates - 1) * occ
            Er = read_param.read(param, "Er", dtype=(tuple, list), ifprint=True)
            omega_c = read_param.read(param, "omega_c", dtype=(int, float), ifprint=True)
            omega, S = Ohmic_MSH(N=N, nstates=nstates, Er=Er, omega_c=omega_c)
            param["shift"] = S
    else:
        raise IndexError(f"Bath Type of \"{bath}\" Is Not Supported")

    omega = np.array(omega)
    assert len(omega) == qmodes, "Not Enough Frequencies for All The Modes"

    # gik, shift for qmode (k) on PES (i)
    if "shift" in param:
        print(">>> Use <shift> as input")
        Sk = np.array(read_param.read(param, "shift", dtype=(list, tuple), ifprint=True))
        assert Sk.shape == (nstates, qmodes), f"Incorrect Shape for Linear Electron-phonon Coupling Constants: {Sk.shape}, required: {(nstates, qmodes)}"
        ck = np.zeros(Sk.shape)
        for f in range(nstates):
            sum_Sk2_f = 0
            for k in range(qmodes):
                ck[f, k] = omega[k]**2 * Sk[f, k]
                sum_Sk2_f += 0.5 * omega[k]**2 * Sk[f, k]**2
            eelec[f, f] += sum_Sk2_f
    elif "ck" in param:
        print(">>> Use <ck> as input")
        ck = np.array(read_param.read(param, "ck", dtype=(list, tuple), ifprint=True))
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
    #n_cpu = read_param.read(param, "n_cpu", default=16, dtype=int)
    #cpu_count = multiprocessing.cpu_count()
    #n_cpu = min(cpu_count, n_cpu)
    jobname = read_param.read(param, "jobname", dtype=str, ifprint=True)
    path_outFile = f"{jobname}.RDM.csv"
    path_chkFile = f"{jobname}.chk"

    tau = read_param.read(param, "tau", dtype=(float, int), ifprint=True)                       # propagation time step
    nsc = read_param.read(param, "nsc", default=1, dtype=int, ifprint=True)                         # number of propagation steps
    mrk = read_param.read(param, "mrk", dtype=int, ifprint=True)                         # max rank for ksl propagation (for auto, mrk is initial value)
    mode = read_param.read(param, "mode", default="normal", dtype=str, ifprint=True)     # mode of simulation: auto/normal
    eps = read_param.read(param, "eps", default=1e-14, dtype=float, ifprint=True)
    
    # if mode is auto, read parameters for auto
    if mode == "auto":
        mrk_step = read_param.read(param, "mrk_step", default=5, dtype=int, ifprint=True)
        tau_step = read_param.read(param, "tau_step", default=2, dtype=int, ifprint=True)
        tol = read_param.read(param, "tol", default=0.001, dtype=float, ifprint=True)
        tau_check = read_param.read(param, "tau_check", default=20, dtype=int, ifprint=True)
        reduced_tol = tol/nsc
    #start FUNCTION IN TEST
    elif mode == "3RF":
        # read steps for t1, t2, t3
        # in format of [range_t1, range_t2, range_t3]
        # for each range_tn, it is in format of [start, end, step], here <end> is not included.
        tau_3RF = read_param.read(param, "tau_3RF", default=[[0, 1, 1], [0, 1, 1], [0, 1, 1]], dtype=(list, tuple), ifprint=True)
        t1_list = list(range(tau_3RF[0][0], tau_3RF[0][1], tau_3RF[0][2]))
        t2_list = list(range(tau_3RF[1][0], tau_3RF[1][1], tau_3RF[1][2]))
        t3_list = list(range(tau_3RF[2][0], tau_3RF[2][1], tau_3RF[2][2]))
        ndt1, ndt2, ndt3 = tau_3RF[0][2], tau_3RF[1][2], tau_3RF[2][2]
    #end FUNCTION IN TEST
    else: mode = "normal"

    save_style = read_param.read(param, "save_style", default="Hao", dtype=str, ifprint=True)

    TCFs = read_param.read(param, "TCFs", default=[], dtype=(tuple, list), ifprint=True)

    ifFullTFD = read_param.read(param, "full_TFD", default=False, dtype=bool, ifprint=True)
    if kT == 0.0: 
        ifFullTFD = False
        print("[!] Warning: for zero-temperature case, fullTFD should always be set as False, now it's automatically shut off.")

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

        tt_vec_States = tt_electronic_vectors(nstates=nstates)      # vectors for electronic states
        tt_mat_States = tt_electronic_operators(nstates=nstates)    # operators for electronic states

    # TT-TFD only for nuclear DOFs
    elif not ifFullTFD:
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

    elif ifFullTFD:
        memory_approx = (16 * (2*qmodes)**3 * occ[0]**2) / (1024**3)
        print(f">>> Use TT-full-TFD, mem. approx. {memory_approx:.5f} GB")
        beta = 1.0 / kT
        DOFn = 2*qmodes
        H = tt_MSH_Condon_Bogoliubov_fullTFD(nstates=nstates,
                                             qmodes=qmodes,
                                             He=eelec,
                                             omega=omega,
                                             gik=gik,
                                             occ=occ,
                                             beta=beta,
                                             eps=eps)
        OCC = np.array(occ + occ)

        tt_vec_States = tt_electronic_vectors_fullTFD(nstates=nstates)      # vectors for electronic states
        tt_mat_States = tt_electronic_operators_fullTFD(nstates=nstates)    # operators for electronic states

    if ("1-time_correlation_function" in TCFs) and (mode == "normal"):
        _1TCF_d = np.array(read_param.read(param, "dipole", dtype=(list, tuple), ifprint=True)) # dipole operator for eDOFs, suppose to be real and Hermitian
        tt_1TCF_d = tt.kron(tt.matrix(_1TCF_d), tt.eye(n=OCC))
    #start FUNCTION IN TEST
    if (mode == "3RF"):
        _3RF_d = np.array(read_param.read(param, "dipole", dtype=(list, tuple), ifprint=True)) # dipole operator for eDOFs, suppose to be real and Hermitian
        tt_3RF_d = tt.kron(tt.matrix(_3RF_d), tt.eye(n=OCC))
    #end FUNCTION IN TEST

    """
        Build initial ground state
    """
    #if not if_recover:
    tt_psi0 = tt.vector(ini_state)
    if ifFullTFD:
        tt_vec_1 = np.zeros((nstates), dtype=object)
        tt_vec_1[0] = 1
        tt_vec_1 = tt.vector(tt_vec_1)
        tt_psi0 = tt.kron(tt_psi0, tt_vec_1)
    for k in range(DOFn):
        gs = np.zeros((OCC[k]), dtype=np.complex128)
        gs[0] = 1.0
        tt_gs = tt.vector(gs)
        tt_psi0 = tt.kron(tt_psi0, tt_gs)
    #start FUNCTION IN TEST
    """
    if (mode == "3RF"):
        tt_3RF_d_psi = tt.matvec(tt_3RF_d, tt_psi0)
    #end FUNCTION IN TEST
    elif ("1-time_correlation_function" in TCFs) and (mode == "normal"):
        tt_1TCF_d_psi = tt.matvec(tt_1TCF_d, tt_psi0)
    """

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

    """
        Build TCF functions
    """

    label_TCFs= []  # element: str
    list_TCFs = []  # element: function
    # C(t) = <Psi(0)|Psi(t)>
    if "autocorrelation_function" in TCFs:
        label_TCFs.append("C(t)_real")
        label_TCFs.append("C(t)_imag")
        list_TCFs.append(lambda y: tt.dot(tt_psi0, y).real)  # use global variable tt_psi0 as the initial wavepacket
        list_TCFs.append(lambda y: tt.dot(tt_psi0, y).imag)
    if ("1-time_correlation_function" in TCFs) and (mode == "normal"): # J1(t) = Tr[d(0) d(t) \rho(0)]
        label_TCFs.append("J1_real")
        label_TCFs.append("J1_imag")
        list_TCFs.append(lambda y: tt.dot(tt_1TCF_d_psi, tt.matvec(tt_1TCF_d, y)).real)  # use global variable tt_1TCF_d_psi, tt_1TCF_d as the initial wavepacket
        list_TCFs.append(lambda y: tt.dot(tt_1TCF_d_psi, tt.matvec(tt_1TCF_d, y)).imag)
    #start FUNCTION IN TEST
    if ("3RF_R1" in TCFs) and (mode == "3RF"):   # R1(t1,t2,t3) = TR[ d(t1) d(t1+t2) d(t1+t2+t3) d(0) \rho(0) ]
        label_TCFs.append("3RF_R1_real")
        label_TCFs.append("3RF_R1_imag")
        list_TCFs.append(lambda y: tt.dot(y, tt.matvec(tt_3RF_d, yd)).real)  # use global variable tt_3RF_d_psi, tt_3RF_d as the initial wavepacket
        list_TCFs.append(lambda y: tt.dot(y, tt.matvec(tt_3RF_d, yd)).imag)
        path_3RF = f"{jobname}_3RF_R1.csv"
    elif ("3RF_R2" in TCFs) and (mode == "3RF"): # R2(t1,t2,t3) = TR[ d(0) d(t1+t2) d(t1+t2+t3) d(t1) \rho(0) ]
        label_TCFs.append("3RF_R2_real")
        label_TCFs.append("3RF_R2_imag")
        list_TCFs.append(lambda y: tt.dot(yd, tt.matvec(tt_3RF_d, y)).real)  # use global variable tt_3RF_d_psi, tt_3RF_d as the initial wavepacket
        list_TCFs.append(lambda y: tt.dot(yd, tt.matvec(tt_3RF_d, y)).imag)
        path_3RF = f"{jobname}_3RF_R2.csv"
    elif ("3RF_R3" in TCFs) and (mode == "3RF"): # R3(t1,t2,t3) = TR[ d(0) d(t1) d(t1+t2+t3) d(t1+t2) \rho(0) ]
        label_TCFs.append("3RF_R3_real")                                                                                                                                         
        label_TCFs.append("3RF_R3_imag")                                                                                                                                         
        list_TCFs.append(lambda y: tt.dot(yd, tt.matvec(tt_3RF_d, y)).real)  # use global variable tt_3RF_d_psi, tt_3RF_d as the initial wavepacket   
        list_TCFs.append(lambda y: tt.dot(yd, tt.matvec(tt_3RF_d, y)).imag)
        path_3RF = f"{jobname}_3RF_R3.csv"
    elif ("3RF_R4" in TCFs) and (mode == "3RF"): # R4(t1,t2,t3) = TR[ d(t1+t2+t3) d(t1+t2) d(t1) d(0) \rho(0) ]
        label_TCFs.append("3RF_R4_real")
        label_TCFs.append("3RF_R4_imag")
        list_TCFs.append(lambda y: tt.dot(y, tt.matvec(tt_3RF_d, yd)).real)  # use global variable tt_3RF_d_psi, tt_3RF_d as the initial wavepacket
        list_TCFs.append(lambda y: tt.dot(y, tt.matvec(tt_3RF_d, yd)).imag)
        path_3RF = f"{jobname}_3RF_R4.csv"
    #end FUNCTION IN TEST

    def save(path:str, t:float, y:tt.vector, t1:float=0, t2:float=0, t3:float=0, create_file=False):
        global label_observables, list_observables
        global label_TCFs, list_TCFs
        global mode
        if (mode not in ["3RF"]):
            if t == 0.0:
                create_outFile(path, ["time"]+label_observables+label_TCFs)
            values = [t]
            for j in range(len(label_observables)):
                values.append(list_observables[j][1](tt.dot(tt.matvec(list_observables[j][0], y), y)))
            for k in range(len(label_TCFs)):
                values.append(list_TCFs[k](y))
            write_outFile(path, values)
        #start FUNCTION IN TEST
        if (mode == "3RF"):
            if create_file:
                create_outFile(path, ["t1", "t2", "t3"]+label_TCFs)
            values = [t1, t2, t3]
            for k in range(len(label_TCFs)):
                values.append(list_TCFs[k](y))
            write_outFile(path, values)
        #end FUNCTION IN TEST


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
            if ("1-time_correlation_function" in TCFs):
                tt_1TCF_d_psi = tt.matvec(tt_1TCF_d, y)
        else:
            y = recover_data["y"]
            if ("1-time_correlation_function" in TCFs):
                tt_1TCF_d_psi = recover_data["tt_1TCF_d_psi"]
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
            chk_data["param"] = param.copy()
            chk_data["t"] = t
            #global y
            chk_data["y"] = y.copy()
            if ("1-time_correlation_function" in TCFs) and (mode == "normal"):
                chk_data["tt_1TCF_d_psi"] = tt_1TCF_d_psi.copy()
            if os.path.exists(path):
                with open(path+".tmp", "wb") as chkFile:
                    pickle.dump(chk_data, chkFile, -1)
                    print(f">>> Save checkpoint file to {os.path.abspath(path)}")
                os.replace(path+".tmp", path)
            else:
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
                if ("1-time_correlation_function" in TCFs) and (mode == "normal"):
                    tt_1TCF_d_psi = tt.ksl.ksl(H, tt_1TCF_d_psi, tau)
            # print
            print(print_format(t, time.time()-tp0))
            # save
            save(path_outFile, t, y)
            if i % chk_freq == 0:
                save_chk(path_chkFile)
    
    #start FUNCTION IN TEST
    elif mode == "3RF":
        print_format = (">>> t1: {:6.5f}/%6.5f, t2: {:6.5f}/%6.5f, t3: {:6.5f}/%6.5f, runtime: {:10.2f} seconds"%(t1_list[-1]*tau, t2_list[-1]*tau, t3_list[-1]*tau)).format
        y = tt_psi0.copy()
        y = add_rank(y, mrk-1)
        yd = tt.matvec(tt_3RF_d, y)
        y_t1 = y.copy()
        yd_t1 = yd.copy()
        T1 = 0
        if "3RF_R1" in TCFs:
            print(">>> Start Generating Third-Order Response Function R1(t1, t2, t3)")
            # propagate to the first t1 time point
            for nt1 in range(len(t1_list)):
                # propagate y_t1 and yd_t1 by (ndt1 * tau)
                while T1 < t1_list[nt1]:
                    y_t1 = tt.ksl.ksl(H, y_t1, tau)
                    yd_t1 = tt.ksl.ksl(H, yd_t1, tau)
                    T1 += 1

                T2 = 0
                y_t2 = tt.matvec(tt_3RF_d, y_t1) # excited
                yd_t2 = yd_t1.copy()
                for nt2 in range(len(t2_list)):
                    # propagate y_t2 and yd_t2 by (ndt2 * tau)
                    while T2 < t2_list[nt2]:
                        y_t2 = tt.ksl.ksl(H, y_t2, tau)
                        yd_t2 = tt.ksl.ksl(H, yd_t2, tau)
                        T2 += 1

                    T3 = 0
                    y = tt.matvec(tt_3RF_d, y_t2) # excited
                    yd = yd_t2.copy()
                    for nt3 in range(len(t3_list)):
                        # propagate y=y_t3 and yd=yd_t3 by (ndt3 * tau)
                        while T3 < t3_list[nt3]:
                            y = tt.ksl.ksl(H, y, tau)
                            yd = tt.ksl.ksl(H, yd, tau)
                            T3 += 1

                        t1 = T1 * tau
                        t2 = T2 * tau
                        t3 = T3 * tau
                        # save to file
                        save(path_3RF, 0, y, t1=t1, t2=t2, t3=t3, create_file=((nt1 == 0) and (nt2 == 0) and (nt3 == 0)))
                        print(print_format(t1, t2, t3, time.time()-tp0))

            
        elif "3RF_R2" in TCFs:
            print(">>> Start Generating Third-Order Response Function R2(t1, t2, t3)")
            # propagate to the first t1 time point
            for nt1 in range(len(t1_list)):
                # propagate y_t1 and yd_t1 by (ndt1 * tau)
                while T1 < t1_list[nt1]:
                    y_t1 = tt.ksl.ksl(H, y_t1, tau)
                    yd_t1 = tt.ksl.ksl(H, yd_t1, tau)
                    T1 += 1
                
                T2 = 0
                y_t2 = tt.matvec(tt_3RF_d, y_t1) # excited
                yd_t2 = yd_t1.copy()
                for nt2 in range(len(t2_list)):
                    # propagate y_t2 and yd_t2 by (ndt2 * tau)
                    while T2 < t2_list[nt2]:
                        y_t2 = tt.ksl.ksl(H, y_t2, tau)
                        yd_t2 = tt.ksl.ksl(H, yd_t2, tau)
                        T2 += 1     
                        
                    T3 = 0
                    y = y_t2.copy()
                    yd = tt.matvec(tt_3RF_d, yd_t2) # excited
                    for nt3 in range(len(t3_list)):
                        # propagate y=y_t3 and yd=yd_t3 by (ndt3 * tau)
                        while T3 < t3_list[nt3]:
                            y = tt.ksl.ksl(H, y, tau)
                            yd = tt.ksl.ksl(H, yd, tau)
                            T3 += 1 
                            
                        t1 = T1 * tau
                        t2 = T2 * tau
                        t3 = T3 * tau
                        # save to file
                        save(path_3RF, 0, y, t1=t1, t2=t2, t3=t3, create_file=((nt1 == 0) and (nt2 == 0) and (nt3 == 0)))
                        print(print_format(t1, t2, t3, time.time()-tp0))

        elif "3RF_R3" in TCFs:
            print(">>> Start Generating Third-Order Response Function R3(t1, t2, t3)")
            # propagate to the first t1 time point
            for nt1 in range(len(t1_list)): 
                # propagate y_t1 and yd_t1 by (ndt1 * tau)
                while T1 < t1_list[nt1]:
                    y_t1 = tt.ksl.ksl(H, y_t1, tau)
                    yd_t1 = tt.ksl.ksl(H, yd_t1, tau)
                    T1 += 1
                
                T2 = 0
                y_t2 = y_t1.copy()
                yd_t2 = tt.matvec(tt_3RF_d, yd_t1) # excited
                for nt2 in range(len(t2_list)):
                    # propagate y_t2 and yd_t2 by (ndt2 * tau)
                    while T2 < t2_list[nt2]:
                        y_t2 = tt.ksl.ksl(H, y_t2, tau)
                        yd_t2 = tt.ksl.ksl(H, yd_t2, tau)
                        T2 += 1
                        
                    T3 = 0
                    y = tt.matvec(tt_3RF_d, y_t2) # excited
                    yd = yd_t2.copy()
                    for nt3 in range(len(t3_list)):
                        # propagate y=y_t3 and yd=yd_t3 by (ndt3 * tau)
                        while T3 < t3_list[nt3]:
                            y = tt.ksl.ksl(H, y, tau)
                            yd = tt.ksl.ksl(H, yd, tau)
                            T3 += 1
                        
                        t1 = T1 * tau
                        t2 = T2 * tau
                        t3 = T3 * tau
                        # save to file
                        save(path_3RF, 0, y, t1=t1, t2=t2, t3=t3, create_file=((nt1 == 0) and (nt2 == 0) and (nt3 == 0)))
                        print(print_format(t1, t2, t3, time.time()-tp0))


        elif "3RF_R4" in TCFs:
            print(">>> Start Generating Third-Order Response Function R4(t1, t2, t3)")
            # propagate to the first t1 time point
            for nt1 in range(len(t1_list)):
                # propagate y_t1 and yd_t1 by (ndt1 * tau)
                while T1 < t1_list[nt1]:
                    y_t1 = tt.ksl.ksl(H, y_t1, tau)
                    yd_t1 = tt.ksl.ksl(H, yd_t1, tau)
                    T1 += 1

                T2 = 0
                y_t2 = y_t1.copy()
                yd_t2 = tt.matvec(tt_3RF_d, yd_t1) # excited
                for nt2 in range(len(t2_list)):
                    # propagate y_t2 and yd_t2 by (ndt2 * tau)
                    while T2 < t2_list[nt2]:
                        y_t2 = tt.ksl.ksl(H, y_t2, tau)
                        yd_t2 = tt.ksl.ksl(H, yd_t2, tau)
                        T2 += 1

                    T3 = 0
                    y = y_t2.copy()
                    yd = tt.matvec(tt_3RF_d, yd_t2) # excited
                    for nt3 in range(len(t3_list)):
                        # propagate y=y_t3 and yd=yd_t3 by (ndt3 * tau)
                        while T3 < t3_list[nt3]:
                            y = tt.ksl.ksl(H, y, tau)
                            yd = tt.ksl.ksl(H, yd, tau)
                            T3 += 1

                        t1 = T1 * tau
                        t2 = T2 * tau
                        t3 = T3 * tau
                        # save to file
                        save(path_3RF, 0, y, t1=t1, t2=t2, t3=t3, create_file=((nt1 == 0) and (nt2 == 0) and (nt3 == 0)))
                        print(print_format(t1, t2, t3, time.time()-tp0))
    #end FUNCTION IN TEST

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

        state4check = np.argmax(abs(ini_state))
        tt_rho00 = tt_rho[state4check, state4check]

        # time step 0
        if flag_tau:
            print_format = (">>> time: {:6.5f}/%6.5f, pop (tau={}, mrk={}): {:20.18f}, pop (tau={}, mrk={}): {:20.18f}, pop (tau={}, mrk={}): {:20.18f}, pop (tau={}, mrk={}): {:20.18f}, runtime: {:10.2f} seconds"%(nsc*tau)).format
        else:
            print_format = (">>> time: {:6.5f}/%6.5f, pop (tau={}, mrk={}): {:20.18f}, pop (tau={}, mrk={}): {:20.18f}, runtime: {:10.2f} seconds"%(nsc*tau)).format
        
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
            chk_data["param"] = param.copy()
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
            if os.path.exists(path):
                with open(path+".tmp", "wb") as chkFile:
                    pickle.dump(chk_data, chkFile, -1)
                    print(f">>> Save checkpoint file to {os.path.abspath(path)}")
                os.replace(path+".tmp", path)
            else:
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
            if flag_tau:
                save(path_outFile, t, y3)
            else:
                save(path_outFile, t, y1)
        
            if i % chk_freq == 0:
                save_chk(path_chkFile)
        
    print(">>> Normal Termination")
    #os.close(log_fd)
    #pool.close()
    #pool.join()
        

