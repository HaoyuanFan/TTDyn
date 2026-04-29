#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mar 13, 2024

Author: Hao Zeng

"""

"""
LOG

1. (20**/**/**) ***

"""

import numpy as np
import tt

"""
    Electronic Operators
"""
# generate electronic operators: |i><j|
# return a np.ndarray with shape of (nstates, nstates)
# the element with index [i,j] is a tt.matrix of operator |i><j|
def tt_electronic_operators(nstates:int, 
                            dtype=np.complex128) -> np.ndarray:
    tt_mat_e = np.zeros((nstates, nstates), dtype=object)
    for i in range(nstates):
        for j in range(nstates):
            tmp = np.zeros((nstates, nstates), dtype=dtype)
            tmp[i, j] = 1
            tt_mat_e[i, j] = tt.matrix(tmp)
    return tt_mat_e

# generate basic electronic states: |i>
# return a np.ndarray with shape of (nstates)
# the element with index [i] is a tt.vector of state |i>
def tt_electronic_vectors(nstates:int, 
                          dtype=np.complex128) -> np.ndarray:
    tt_vec_e = np.zeros((nstates), dtype=object)
    for i in range(nstates):
        tmp = np.zeros((nstates), dtype=dtype)
        tmp[i] = 1
        tt_vec_e[i] = tt.vector(tmp)
    return tt_vec_e


# generate electronic operators: |i><j| for full TFD
# return a np.ndarray with shape of (nstates, nstates)
# the element with index [i,j] is a tt.matrix of operator |i><j|
def tt_electronic_operators_fullTFD(nstates:int, 
                                    dtype=np.complex128) -> np.ndarray:
    tt_mat_e = np.zeros((nstates, nstates), dtype=object)
    for i in range(nstates):
        for j in range(nstates):
            tmp = np.zeros((nstates, nstates), dtype=dtype)
            tmp[i, j] = 1
            tt_mat_e[i, j] = tt.kron(tt.matrix(tmp), tt.eye(nstates, 1))
    return tt_mat_e

# generate basic electronic states: |i> for full TFD
# return a np.ndarray with shape of (nstates)
# the element with index [i] is a tt.vector of state |i>
def tt_electronic_vectors_fullTFD(nstates:int, 
                                  dtype=np.complex128) -> np.ndarray:
    tt_vec_1 = np.zeros((nstates), dtype=object)
    tt_vec_1[0] = 1
    tt_vec_1 = tt.vector(tt_vec_1)
    tt_vec_e = np.zeros((nstates), dtype=object)
    for i in range(nstates):
        tmp = np.zeros((nstates), dtype=dtype)
        tmp[i] = 1
        tt_vec_e[i] = tt.kron(tt.vector(tmp), tt_vec_1)
    return tt_vec_e

"""
    occupation number representation
"""
# generate number operator \hat{N} = \hat{a}^{\dagger} \hat{a} for a single nuclear mode
# return a tt.matrix
def tt_single_number_operator(occ:int, 
                       dtype=np.complex128) -> tt.matrix:
    assert occ > 1
    numoc = np.diag(np.arange(0, occ, 1, dtype=dtype))
    tt_numoc = tt.matrix(numoc)
    return tt_numoc

# generate ladder operator \hat{a}^{\dagger} and \hat{a} for a single nuclear mode
# return a tuple of tt.matrix: (tt_raising_operator, tt_lowering_operator)
def tt_single_ladder_operator(occ:int, 
                       dtype=np.complex128) -> tuple:
    assert occ > 1
    raising_operator = np.zeros((occ, occ), dtype=dtype)
    lowering_operator = np.zeros((occ, occ), dtype=dtype)
    for i in range(occ-1):
        raising_operator[i+1, i] = np.sqrt(i+1)
        lowering_operator[i, i+1] = raising_operator[i+1, i]
    tt_raising_operator = tt.matrix(raising_operator)
    tt_lowering_operator = tt.matrix(lowering_operator)
    return tt_raising_operator, tt_lowering_operator

# generate number operator \hat{N}_{all, i} = \hat{N}_{i} \otimes \hat{N}_{j \neq i}  for a multi nuclear modes
# return a np.ndarray of tt.matrix
def tt_multi_number_operator(qmodes:int, occ:list, coef:list,
                             dtype=np.complex128) -> np.ndarray:
    assert qmodes == len(occ)
    tt_numocs = np.zeros((qmodes), dtype=object)
    for n in range(0, qmodes):
        tt_tmp = tt.eye(occ[:n])
        tt_tmp = tt.kron(tt_tmp, coef[n] * tt_single_number_operator(occ[n], dtype=dtype))
        tt_tmp = tt.kron(tt_tmp, tt.eye(occ[n+1:]))
        tt_numocs[n] = tt_tmp
    return tt_numocs

# generate ladder operator \hat{a}_{all, i} = \hat{a}_{i} \otimes \hat{a}_{j \neq i} for multi nuclear modes
# return two np.ndarray of tt.matrix
def tt_multi_ladder_operator(qmodes:int, occ:list, coef:list,
                             dtype=np.complex128) -> np.ndarray:
    assert len(occ) == qmodes
    tt_raising_operators = np.zeros((qmodes), dtype=object)
    tt_lowering_operators = np.zeros((qmodes), dtype=object)
    for n in range(0, qmodes):
        tt_tmp_up, tt_tmp_dw = tt_single_ladder_operator(occ[n], dtype=dtype)
        tt_tmp = tt.eye(occ[:n])
        tt_tmp = tt.kron(tt_tmp, coef[n]*tt_tmp_up)
        tt_tmp = tt.kron(tt_tmp, tt.eye(occ[n+1:]))
        tt_raising_operators[n] = tt_tmp
        tt_tmp = tt.eye(occ[:n])
        tt_tmp = tt.kron(tt_tmp, coef[n]*tt_tmp_dw)
        tt_tmp = tt.kron(tt_tmp, tt.eye(occ[n+1:]))
        tt_lowering_operators[n] = tt_tmp
    return tt_raising_operators, tt_lowering_operators

"""
    Model Hamiltonian
"""

# generate digonal part Hamiltonian of multi-state harmonic model
# \hat{H}_{zero} = \sum_{i}^{nstates} \hat{H}_{i}
# where \hat{H}_{i} = \epsilon_{i} + \sum_{k}^{qmodes} [\hbar \omega_{k} \hat{a}^{\dagger}_{k} \hat{a}_{k} + g_{i,k} (\hat{a}^{\dagger}_{k} + \hat{a}_{k})]
"""
# WRONG CODE
def tt_MSH_Hamiltonian_zero(nstates:int, qmodes:int,
                            vertical_shift:np.ndarray, 
                            omega:np.ndarray, 
                            gik:np.ndarray,
                            occ:list[int],
                            hbar:float=1.0,
                            eps:float=1e-10,
                            dtype=np.complex128) -> tt.matrix:
    assert len(vertical_shift) == nstates
    assert len(omega) == qmodes
    assert gik.shape == (nstates, qmodes)
    assert len(occ) == qmodes
    tt_mat_es = tt_electronic_operators(nstates, dtype)           # electronic matrices |i><j|
    tt_Nk = tt_multi_number_operator(qmodes, occ, hbar*omega, dtype)          # number operators N
    print(f"[!] Constructing operator N part of Hamiltonian")
    tt_H_zero = 0 * tt.kron(tt.eye([nstates]), tt.eye(occ))       # \hat{H}_{zero}
    for k in range(qmodes):
        tt_H_zero = tt_H_zero + tt.kron(tt.eye([nstates]), tt_Nk[k])
        print(f"    modes [{k+1}/{qmodes}]", end="\r")
        #print(tt_H_zero.tt.r)
    # construct the Hamiltonian (Hi*|i><i|) for each electronic state |i><i|
    for i in range(nstates):
        print(f"[!] Constructing H_{i} ({i+1}/{nstates})")
        tt_ups, tt_dws = tt_multi_ladder_operator(qmodes, occ, gik[i, :], dtype) # ladder operators a and a+
        tt_xk = tt_ups + tt_dws                                       # displacement operators x = (a+ + a)
        tt_Hi = tt.eye(occ)
        # construct the Hi mode by mode
        for k in range(qmodes):
            tt_Hi = tt_Hi + tt_xk[k]
            tt_Hi = tt_Hi.round(eps)
            print(f"    modes [{k+1}/{qmodes}]", end="\r")
        tt_H_zero = tt_H_zero + tt.kron(vertical_shift[i] * tt_mat_es[i, i], tt_Hi)
        tt_H_zero = tt_H_zero.round(eps)
    return tt_H_zero

def tt_MSH_Hamiltonian_zero_Bogoliubov(nstates:int, qmodes:int,
                                       vertical_shift:np.ndarray, 
                                       omega:np.ndarray, 
                                       gik:np.ndarray,
                                       occ:list[int],
                                       beta:float,
                                       hbar:float=1.0,
                                       eps:float=1e-10,
                                       dtype=np.complex128) -> tt.matrix:
    assert len(vertical_shift) == nstates
    assert len(omega) == qmodes
    assert gik.shape == (nstates, qmodes)
    assert len(occ) == qmodes
    # beta and theta_k
    thetak=np.zeros((qmodes))                               # temperature-dependent mixing parameter in TFD
    sinhthetak=np.zeros((qmodes))                           # sinh(theta)
    coshthetak=np.zeros((qmodes))                           # cosh(theta)
    for i in range(qmodes):
        thetak[i] = np.arctanh(np.exp(-beta*omega[i]/2))    # theta, defined for harmonic models
        sinhthetak[i] = np.sinh(thetak[i])                  # sinh(theta)
        coshthetak[i] = np.cosh(thetak[i])                  # cosh(theta)
    tt_mat_es = tt_electronic_operators(nstates, dtype)             # electronic matrices |i><j|
    tt_Nk = tt_multi_number_operator(qmodes, occ, hbar*omega, dtype)            # number operators N
    print(f"[!] Constructing operator N part of Hamiltonian")
    # single N operator
    tt_numoc = tt_Nk[0]
    for k in range(1, qmodes):
        tt_numoc = tt_numoc + tt_Nk[k]
        tt_numoc = tt_numoc.round(eps)
    # N operator for real space
    tt_N_real = tt.kron(tt.eye([nstates]), tt_numoc)
    tt_N_real = tt.kron(tt_N_real, tt.eye(occ))
    # N operator for fictional space
    tt_N_tilde = tt.kron(tt.eye([nstates]), tt.eye(occ))
    tt_N_tilde = tt.kron(tt_N_tilde, tt_numoc)
    tt_H_zero = tt_N_real - tt_N_tilde
    print(f"    modes [{1}/{qmodes}]", end="\r")
    #print(tt_H_zero.tt.r)
    # construct the Hamiltonian (Hi*|i><i|) for each electronic state |i><i|
    for i in range(nstates):
        print(f"[!] Constructing H_{i} ({i+1}/{nstates})")
        tt_ups0, tt_dws0 = tt_multi_ladder_operator(qmodes, occ, gik[i, :]*coshthetak, dtype)   # ladder operators a and a+
        tt_ups1, tt_dws1 = tt_multi_ladder_operator(qmodes, occ, gik[i, :]*sinhthetak, dtype)   # ladder operators a and a+
        tt_xk0 = tt_ups0 + tt_dws0                                         # displacement operators x = (a+ + a)
        tt_xk1 = tt_ups1 + tt_dws1                                         # displacement operators x = (a+ + a)
        tt_Hi = tt.eye(occ+occ)
        # construct the Hi mode by mode
        for k in range(qmodes): 
            tt_Hi = tt_Hi + tt.kron(tt_xk0[k], tt.eye(occ)) + tt.kron(tt.eye(occ), tt_xk1[k])
            tt_Hi = tt_Hi.round(eps)
            print(f"    modes [{k+1}/{qmodes}]", end="\r")
        tt_H_zero = tt_H_zero + tt.kron(vertical_shift[i] * tt_mat_es[i, i], tt_Hi)
        tt_H_zero = tt_H_zero.round(eps)
    return tt_H_zero
"""
    
# generate Condon non-diagonal part of electronic Hamiltonian of multi-state harmonic model
# \hat{H}_{int} = \sum_{i \neq j}^{nstates} V_{ij} \otimes \hat{I}_N
"""
# WRONG CODE
def tt_MSH_Hamiltonian_int_Condon(nstates:int, qmodes:int,
                                  coupling_matrix:np.ndarray,
                                  occ:list[int],
                                  eps:float=1e-10,
                                  dtype=np.complex128) -> tt.matrix:
    assert coupling_matrix.shape == (nstates, nstates)
    assert len(occ) == qmodes
    # remove diagnol elements as 0
    He = coupling_matrix.copy()
    for i in range(nstates):
        He[i, i] = 0
    tt_He = tt.matrix(He)
    tt_He = tt.kron(tt_He, tt.eye(occ))
    return tt_He
"""

def tt_MSH_Condon(nstates:int, qmodes:int,
                  He:np.ndarray, 
                  omega:np.ndarray, 
                  gik:np.ndarray,
                  occ:list,
                  hbar:float=1.0,
                  eps:float=1e-10,
                  dtype=np.complex128) -> tt.matrix:
    # check
    assert He.shape == (nstates, nstates)
    assert len(omega) == qmodes
    assert gik.shape == (nstates, qmodes)
    assert len(occ) == qmodes
    
    # electronic energy operator
    tt_He = tt.matrix(He)
    tt_He = tt.kron(tt_He, tt.eye(occ))

    # Construct number operator as TT
    tt_numoc = tt.eye(occ) * 0.0
    for k in range(qmodes):
        tmp = tt.eye(occ[:k])
        tmp = tt.kron(tmp, (hbar*omega[k]) * tt_single_number_operator(occ[k], dtype=dtype))
        tmp = tt.kron(tmp, tt.eye(occ[k+1:]))
        tt_numoc = tt_numoc + tmp
        tt_numoc = tt_numoc.round(eps)
    tt_numoc_real = tt.kron(tt.eye(nstates, 1), tt_numoc)

    # electronic operator
    tt_mat_es = tt_electronic_operators(nstates, dtype)
    # displacement operator x = a^+ + a^
    tt_xs = np.zeros((qmodes), dtype=object)
    for k in range(qmodes):
        tmp = tt_single_ladder_operator(occ[k], dtype)
        tt_xs[k] = (tmp[0] + tmp[1]).round(eps)

    H = tt_He + tt_numoc_real
    H.round(eps)
    # energy of bath displacement part (real space)
    tt_energy = tt.kron(tt.eye(nstates, 1), tt.eye(occ)) * 0.0
    for i in range(nstates):
        tmp_energy = tt.eye(occ) * 0.0
        for k in range(qmodes):
            tmp = tt.eye(occ[:k])
            tmp = tt.kron(tmp, gik[i, k] * tt_xs[k])
            tmp = tt.kron(tmp, tt.eye(occ[k+1:]))
            tmp_energy = tmp_energy + tmp
            tmp_energy = tmp_energy.round(eps)
        tmp_energy = tt.kron(tt_mat_es[i, i], tmp_energy)
        tt_energy = tt_energy + tmp_energy
        tt_energy = tt_energy.round(eps)
    H = H + tt_energy
    H = H.round(eps)
    # return Hamiltonian
    return H


def tt_MSH_Condon_Bogoliubov(nstates:int, qmodes:int,
                             He:np.ndarray, 
                             omega:np.ndarray, 
                             gik:np.ndarray,
                             occ:list,
                             beta:float,
                             hbar:float=1.0,
                             eps:float=1e-100,
                             dtype=np.complex128) -> tt.matrix:
    # check
    assert He.shape == (nstates, nstates)
    assert len(omega) == qmodes
    assert gik.shape == (nstates, qmodes)
    assert len(occ) == qmodes
    
    # beta and theta_k
    thetak=np.zeros((qmodes))                               # temperature-dependent mixing parameter in TFD
    sinhthetak=np.zeros((qmodes))                           # sinh(theta)
    coshthetak=np.zeros((qmodes))                           # cosh(theta)
    for i in range(qmodes):
        thetak[i] = np.arctanh(np.exp(-beta*omega[i]/2))    # theta, defined for harmonic models
        sinhthetak[i] = np.sinh(thetak[i])                  # sinh(theta)
        coshthetak[i] = np.cosh(thetak[i])                  # cosh(theta)
    
    # electronic energy operator
    tt_He = tt.matrix(He)
    tt_He = tt.kron(tt_He, tt.eye(occ+occ))

    # Construct number operator as TT
    tt_numoc = tt.eye(occ) * 0.0
    for k in range(qmodes):
        tmp = tt.eye(occ[:k])
        tmp = tt.kron(tmp, (hbar*omega[k]) * tt_single_number_operator(occ[k], dtype=dtype))
        tmp = tt.kron(tmp, tt.eye(occ[k+1:]))
        tt_numoc = tt_numoc + tmp
        tt_numoc = tt_numoc.round(eps)
    tt_numoc_real = tt.kron(tt.eye(nstates, 1), tt_numoc)
    tt_numoc_real = tt.kron(tt_numoc_real, tt.eye(occ))
    tt_numoc_fict = tt.kron(tt.eye(nstates, 1), tt.eye(occ))
    tt_numoc_fict = tt.kron(tt_numoc_fict, tt_numoc)

    # electronic operator
    tt_mat_es = tt_electronic_operators(nstates, dtype)
    # displacement operator x = a^+ + a^
    tt_xs = np.zeros((qmodes), dtype=object)
    for k in range(qmodes):
        tmp = tt_single_ladder_operator(occ[k], dtype)
        tt_xs[k] = (tmp[0] + tmp[1]).round(eps)

    H = tt_He + tt_numoc_real - tt_numoc_fict
    H.round(eps)
    # energy of bath displacement part (real space)
    tt_energy = tt.kron(tt.eye(nstates, 1), tt.eye(occ+occ)) * 0.0
    for i in range(nstates):
        tmp_energy = tt.eye(occ) * 0.0
        for k in range(qmodes):
            tmp = tt.eye(occ[:k])
            tmp = tt.kron(tmp, (gik[i, k] * coshthetak[k]) * tt_xs[k])
            tmp = tt.kron(tmp, tt.eye(occ[k+1:]))
            tmp_energy = tmp_energy + tmp
            tmp_energy = tmp_energy.round(eps)
        tmp_energy = tt.kron(tt_mat_es[i, i], tmp_energy)
        tmp_energy = tt.kron(tmp_energy, tt.eye(occ))
        tt_energy = tt_energy + tmp_energy
        tt_energy = tt_energy.round(eps)
    H = H + tt_energy
    H = H.round(eps)
    # energy of bath displacement part (fictional space)
    tt_energy = tt.kron(tt.eye(nstates, 1), tt.eye(occ+occ)) * 0.0
    for i in range(nstates):
        tmp_energy = tt.eye(occ) * 0.0
        for k in range(qmodes):
            tmp = tt.eye(occ[:k])
            tmp = tt.kron(tmp, (gik[i, k] * sinhthetak[k]) * tt_xs[k])
            tmp = tt.kron(tmp, tt.eye(occ[k+1:]))
            tmp_energy = tmp_energy + tmp
            tmp_energy = tmp_energy.round(eps)
        tmp_energy = tt.kron(tt.eye(occ), tmp_energy)
        tmp_energy = tt.kron(tt_mat_es[i, i], tmp_energy)
        tt_energy = tt_energy + tmp_energy
        tt_energy = tt_energy.round(eps)
    H = H + tt_energy
    H = H.round(eps)
    # return Hamiltonian
    return H
    
    
def tt_MSH_Condon_Bogoliubov_fullTFD(nstates:int, qmodes:int,
                                     He:np.ndarray, 
                                     omega:np.ndarray, 
                                     gik:np.ndarray,
                                     occ:list,
                                     beta:float,
                                     hbar:float=1.0,
                                     eps:float=1e-100,
                                     dtype=np.complex128) -> tt.matrix:
    # check
    assert He.shape == (nstates, nstates)
    assert len(omega) == qmodes
    assert gik.shape == (nstates, qmodes)
    assert len(occ) == qmodes
    
    # beta and theta_k
    thetak=np.zeros((qmodes))                               # temperature-dependent mixing parameter in TFD
    sinhthetak=np.zeros((qmodes))                           # sinh(theta)
    coshthetak=np.zeros((qmodes))                           # cosh(theta)
    for i in range(qmodes):
        thetak[i] = np.arctanh(np.exp(-beta*omega[i]/2))    # theta, defined for harmonic models
        sinhthetak[i] = np.sinh(thetak[i])                  # sinh(theta)
        coshthetak[i] = np.cosh(thetak[i])                  # cosh(theta)
    
    # electronic energy operator with fictious part H_tilde as 0
    tt_He = tt.matrix(He)
    tt_He = tt.kron(tt_He, tt.eye(nstates, 1))
    tt_He = tt.kron(tt_He, tt.eye(occ+occ))

    # Construct number operator as TT
    tt_numoc = tt.eye(occ) * 0.0
    for k in range(qmodes):
        tmp = tt.eye(occ[:k])
        tmp = tt.kron(tmp, (hbar*omega[k]) * tt_single_number_operator(occ[k], dtype=dtype))
        tmp = tt.kron(tmp, tt.eye(occ[k+1:]))
        tt_numoc = tt_numoc + tmp
        tt_numoc = tt_numoc.round(eps)
    tt_numoc_real = tt.kron(tt.eye(nstates, 2), tt_numoc)
    tt_numoc_real = tt.kron(tt_numoc_real, tt.eye(occ))
    tt_numoc_fict = tt.kron(tt.eye(nstates, 2), tt.eye(occ))
    tt_numoc_fict = tt.kron(tt_numoc_fict, tt_numoc)

    # electronic operator
    tt_mat_es = tt_electronic_operators(nstates, dtype)
    # displacement operator x = a^+ + a^
    tt_xs = np.zeros((qmodes), dtype=object)
    for k in range(qmodes):
        tmp = tt_single_ladder_operator(occ[k], dtype)
        tt_xs[k] = (tmp[0] + tmp[1]).round(eps)

    H = tt_He + tt_numoc_real - tt_numoc_fict
    H.round(eps)
    # energy of bath displacement part (real space)
    tt_energy = tt.kron(tt.eye(nstates, 2), tt.eye(occ+occ)) * 0.0
    for i in range(nstates):
        tmp_energy = tt.eye(occ) * 0.0
        for k in range(qmodes):
            tmp = tt.eye(occ[:k])
            tmp = tt.kron(tmp, (gik[i, k] * coshthetak[k]) * tt_xs[k])
            tmp = tt.kron(tmp, tt.eye(occ[k+1:]))
            tmp_energy = tmp_energy + tmp
            tmp_energy = tmp_energy.round(eps)
        tmp_energy = tt.kron(tt.kron(tt_mat_es[i, i], tt.eye(nstates, 1)), tmp_energy)
        tmp_energy = tt.kron(tmp_energy, tt.eye(occ))
        tt_energy = tt_energy + tmp_energy
        tt_energy = tt_energy.round(eps)
    H = H + tt_energy
    H = H.round(eps)
    # energy of bath displacement part (fictional space)
    tt_energy = tt.kron(tt.eye(nstates, 2), tt.eye(occ+occ)) * 0.0
    for i in range(nstates):
        tmp_energy = tt.eye(occ) * 0.0
        for k in range(qmodes):
            tmp = tt.eye(occ[:k])
            tmp = tt.kron(tmp, (gik[i, k] * sinhthetak[k]) * tt_xs[k])
            tmp = tt.kron(tmp, tt.eye(occ[k+1:]))
            tmp_energy = tmp_energy + tmp
            tmp_energy = tmp_energy.round(eps)
        tmp_energy = tt.kron(tt.eye(occ), tmp_energy)
        tmp_energy = tt.kron(tt.kron(tt_mat_es[i, i], tt.eye(nstates, 1)), tmp_energy)
        tt_energy = tt_energy + tmp_energy
        tt_energy = tt_energy.round(eps)
    H = H + tt_energy
    H = H.round(eps)
    # return Hamiltonian
    return H
    
    



