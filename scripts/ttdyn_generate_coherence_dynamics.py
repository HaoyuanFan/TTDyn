#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# author: Hao Zeng
# created on Aug 21, 2025
# latest updated on Aug 21, 2025
"""
    This script aims to generate RDM dynamics of pure |i><j| elements by linear combination of 
    arbitrary RDM dynamics started from various initial states (need to be full rank).
"""

import os
import sys
import argparse


parser = argparse.ArgumentParser(description='Linear Combination for RDM Dynamics of All Elements')
parser.add_argument('-j', '--jobname', help='jobname, default is DEFAULT', type=str, default="DEFAULT")
parser.add_argument('-st', '--style', help='specify the style of RDM files, QCDyn/TTDyn, default is TTDyn', type=str, default='TTDyn')
parser.add_argument('-o', '--output', help='specify what kind of files to output, RDM/U/F/dotF, default is RDM. Multiple outputs are allowed, please seperate with \"/\".', type=str, default='RDM')
parser.add_argument('-n', '--nstates', help='number of electronic states, int, default is 2', type=int, default=2)
parser.add_argument('-skip_state', '--skip_state', help='skip specific states, typically an all-zero state, default is -1', type=int, default=-1)
parser.add_argument('input_file', nargs='*', help='input the names of RDM files (*.csv)')
args = parser.parse_args()


import numpy as np
import pandas as pd

complex_type = np.complex128

FILE_STYLE = {
    "TTDyn": {
        "complex": {"real": "real",
                    "imag": "imag"},
        "function": lambda i, j, cpx: f"sigma_{i}_{j}_{cpx}"
    },
    "QCDyn": {
        "complex": {"real": "re",
                    "imag": "im"},
        "function": lambda i, j, cpx: f"rho{i}{j}{cpx}"
    }
}

FILE_STYLE_2 = {
    "TTDyn": {
        "complex": {"real": "real",
                    "imag": "imag"},
        "function": lambda name, j, k, u, v, cpx: f"{name}_{j}_{k}_{u}_{v}_{cpx}"
    },
    "QCDyn": {
        "complex": {"real": "re",
                    "imag": "im"},
        "function": lambda name, j, k, u, v, cpx: f"{name}{j}{k}{u}{v}{cpx}"
    }
}

def read_RDM_file(path:str, file_style:str, nstates:int):

    global FILE_STYLE

    df = pd.read_csv(path)
    
    label = lambda i,j,cpx: FILE_STYLE[file_style]["function"](i, j, FILE_STYLE[file_style]["complex"][cpx])

    t = df["time"].to_numpy()
    RDM = np.zeros((len(df), nstates**2), dtype=complex_type)
    for i in range(nstates):
        for j in range(nstates):
            RDM[:, i*nstates+j] = df[label(i, j, "real")] + 1j*df[label(i, j, "imag")]

    return t, RDM


def form_U(RDMs:list, nstates:int):
    assert len(RDMs) == nstates**2
    Nt = len(RDMs[0])
    
    A = np.zeros((nstates**2, nstates**2), dtype=complex_type)
    for i in range(nstates**2):
        A[:, i] = RDMs[i][0, :]
    A_inv = np.linalg.inv(A)
    
    U = np.zeros((Nt, nstates**2, nstates**2), dtype=complex_type)
    for i in range(nstates**2):
        b = np.zeros((nstates**2), dtype=complex_type)
        b[i] = 1
        x = A_inv @ b
        for j in range(nstates**2):
            U[:, :, i] += x[j] * RDMs[j][:, :]

    return U


if __name__ == "__main__":

    jobname = args.jobname
    file_style = args.style
    output = (args.output).split("/")
    nstates = args.nstates
    RDM_files = args.input_file
    skip_state = args.skip_state
    
    original_states = []
    current_states  = []
    for i in range(nstates):
        if i != skip_state:
            original_states.append(i)
            current_states.append(len(current_states))
    f = len(current_states)

    assert len(RDM_files) == nstates**2

    for path in RDM_files:
        assert os.path.isfile(path)

    assert file_style in FILE_STYLE.keys()

    ### Read RDM Dynamics and Form Dynamical Map U(t)
    t0 = read_RDM_file(RDM_files[0], file_style, nstates)[0]
    dt = t0[1] - t0[0]
    RDMs = []
    for path in RDM_files:
        t, RDM = read_RDM_file(path, file_style, nstates)
        assert np.sum(t == t0) == len(t0)
        RDMs.append(RDM)
    Ut = form_U(RDMs, nstates)

    if "RDM" in output:
        label = lambda i,j,cpx: FILE_STYLE[file_style]["function"](i, j, FILE_STYLE[file_style]["complex"][cpx])
        for iu in range(f):
            for iv in range(f):
                df = pd.DataFrame()
                df["time"] = t0
                for ij in range(f):
                    for ik in range(f):
                        new_j, new_k, new_u, new_v = current_states[ij], current_states[ik], current_states[iu], current_states[iv]
                        j, k, u, v = original_states[ij], original_states[ik], original_states[iu], original_states[iv]
                        df[label(new_j, new_k, "real")] = Ut[:, j*nstates+k, u*nstates+v].real
                        df[label(new_j, new_k, "imag")] = Ut[:, j*nstates+k, u*nstates+v].imag
                savePath = f"{jobname}_{new_u}{new_v}.csv"
                df.to_csv(savePath, index=False, float_format="%.20f")
                print(f">>> Save RDM({u}, {v}) dynamics to file \"{os.path.abspath(savePath)}\"")

    if "U" in output:
        name = "U"
        label = lambda j, k, u, v, cpx: FILE_STYLE_2[file_style]["function"](name, j, k, u, v, FILE_STYLE_2[file_style]["complex"][cpx])
        df = pd.DataFrame()
        df["time"] = t0
        for ij in range(f):
            for ik in range(f):
                df = df.copy()
                for iu in range(f):
                    for iv in range(f):
                        new_j, new_k, new_u, new_v = current_states[ij], current_states[ik], current_states[iu], current_states[iv]
                        j, k, u, v = original_states[ij], original_states[ik], original_states[iu], original_states[iv]
                        df[label(new_j, new_k, new_u, new_v, "real")] = Ut[:, j*nstates+k, u*nstates+v].real
                        df[label(new_j, new_k, new_u, new_v, "imag")] = Ut[:, j*nstates+k, u*nstates+v].imag
        savePath = f"{jobname}_U.csv"
        df.to_csv(savePath, index=False, float_format="%.20f")
        print(f">>> Save dynamical map to file \"{os.path.abspath(savePath)}\"")

    if "F" in output:
        
        F = 1j * np.gradient(Ut, dt, axis=0, edge_order=2) # F(t) = i \dot{U}(t)

        name = "F"
        label = lambda j, k, u, v, cpx: FILE_STYLE_2[file_style]["function"](name, j, k, u, v, FILE_STYLE_2[file_style]["complex"][cpx])
        df = pd.DataFrame()
        df["time"] = t0
        for ij in range(f):
            for ik in range(f):
                df = df.copy()
                for iu in range(f):
                    for iv in range(f):
                        new_j, new_k, new_u, new_v = current_states[ij], current_states[ik], current_states[iu], current_states[iv]
                        j, k, u, v = original_states[ij], original_states[ik], original_states[iu], original_states[iv]
                        df[label(new_j, new_k, new_u, new_v, "real")] = F[:, j*nstates+k, u*nstates+v].real
                        df[label(new_j, new_k, new_u, new_v, "imag")] = F[:, j*nstates+k, u*nstates+v].imag
        savePath = f"{jobname}_F.csv"
        df.to_csv(savePath, index=False, float_format="%.20f")
        print(f">>> Save PFI F_jkuv(t) to file \"{os.path.abspath(savePath)}\"")

    if ("dotF" in output) or ("Fdot" in output):
        
        F = 1j * np.gradient(Ut, dt, axis=0, edge_order=2) # F(t) = i \dot{U}(t)
        dotF = np.gradient(F, dt, axis=0, edge_order=2)

        if file_style == "QCDyn":
            name = "dotF"
        elif file_style == "TTDyn":
            name = "Fdot"
        else:
            raise ValueError(f"file style \"{file_style}\" is not supported")
        label = lambda j, k, u, v, cpx: FILE_STYLE_2[file_style]["function"](name, j, k, u, v, FILE_STYLE_2[file_style]["complex"][cpx])
        df = pd.DataFrame()
        df["time"] = t0
        for ij in range(f):
            for ik in range(f):
                df = df.copy()
                for iu in range(f):
                    for iv in range(f):
                        new_j, new_k, new_u, new_v = current_states[ij], current_states[ik], current_states[iu], current_states[iv]
                        j, k, u, v = original_states[ij], original_states[ik], original_states[iu], original_states[iv]
                        df[label(new_j, new_k, new_u, new_v, "real")] = dotF[:, j*nstates+k, u*nstates+v].real
                        df[label(new_j, new_k, new_u, new_v, "imag")] = dotF[:, j*nstates+k, u*nstates+v].imag
        savePath = f"{jobname}_dotF.csv"
        df.to_csv(savePath, index=False, float_format="%.20f")
        print(f">>> Save PFI dotF_jkuv(t) to file \"{os.path.abspath(savePath)}\"")

    

