#!/usr/bin/env python

"""
Created on 2025/08/02
Updated on 2025/08/02

@author: Hao Zeng
"""

### units
kB = 1.38e-23   # J/K
au2J = 4.35974e-18
au2ps = 0.00002418884254
au2eV = 27.211324570273
au2cm = 219474.6305
K2au = kB / au2J

import argparse
import os
import sys
import time
import re
import json

parser = argparse.ArgumentParser(description='Translate between QCDyn input file and TTDyn input file')
parser.add_argument('-j', '--jobname', help='jobname, default is the name of input file', type=str, default=None)
parser.add_argument('-o', '--output', help='output path, default is ./DEFAULT.json', type=str, default="./DEFAULT.json")
parser.add_argument('-t', '--type', help='translation type, qc2tt/tt2qc, default is qc2tt', type=str, default='qc2tt')
parser.add_argument('-m', '--model', help='model type, SB/MSH/..., default is MSH', type=str, default='MSH')
parser.add_argument('-occ', '--occ', help='number of occupation number basis, should be integar, default is 10', type=int, default=10)
parser.add_argument('-mrk', '--mrk', help='max TT rank, should be integar, default is 10', type=int, default=10)
parser.add_argument('-mode', '--mode', help='TT dynamics mode, normal/auto/..., default is normal, other modes cannot be auto-filled', type=str, default="normal")
parser.add_argument('-mrk_step', '--mrk_step', help='for \"auto\" mode, step for TT max rank increasing, should be integar, default is 5', type=int, default=5)
parser.add_argument('-tau_step', '--tau_step', help='for \"auto\" mode, factor step for TT time step, should be integar, default is 2', type=int, default=2)
parser.add_argument('-tol', '--tolerance', help='for \"auto\" mode, tolerance for TT auto convergence, should be float, default is 0.001', type=float, default=0.001)
parser.add_argument('-tau_check', '--tau_check', help='for \"auto\" mode, step length to check tau convergence, should be integar, default is 1', type=int, default=1)
parser.add_argument('input_files', nargs='*', help='input the name of QCDyn/TTDyn input file (*.inp)')
args = parser.parse_args()



def readSimpleParam(path, param, default="#THROW#"):

    #pattern1 = re.compile(r".*?\"{}\":.*?\"(?P<{}>[\w\.+-]+)\".*".format(param, param))
    pattern2 = re.compile(r".*?{} .*?(?P<{}>[\w\.+-,\w\.+-]+).*".format(param, param))
    with open(path, "r") as f:
        line = f.readline()
        while line != '':
            #m1 = pattern1.match(line)
            m2 = pattern2.match(line)
            #if m1 is not None:
            #    return m1.groupdict()[param]
            if m2 is not None:
                return m2.groupdict()[param]
            line = f.readline()
    
    if default == "#THROW#":
        raise ValueError(f"key \"{param}\" is not founded")
    else:
        return default
    


def readMSHParamFromQCDynInp(path_inp, path_shift,
                                  occ=10, mrk=10,
                                  mode="normal",
                                  mrk_step=5, tau_step=2,
                                  tol=1e-3, tau_check=1):

    import numpy as np
    import pandas as pd

    # read from input file
    nstates      = int(readSimpleParam(path_inp, "DOFe"))
    qmodes       = int(readSimpleParam(path_inp, "DOFn"))
    N            = qmodes // (nstates - 1)

    unit_type              = readSimpleParam(path_inp, "energy_unit", default="none")
    if unit_type == "none":
        energy_unit = 1
        temp_unit = 1
        time_unit = 1
    elif unit_type == "cm-1":
        energy_unit = 1/au2cm
        temp_unit = K2au
        time_unit = 1/au2ps
    elif unit_type == "eV":
        energy_unit = 1/au2eV
        temp_unit = K2au
        time_unit = 1/au2ps
    else:
        raise ValueError(f"the energy unit \"{unit_type}\" is not supported")
    
    epsilon      = list(map(lambda x: energy_unit*float(x), readSimpleParam(path_inp, "epsilon").split(",")))   # convert to au
    gamma_DA     = list(map(lambda x: energy_unit*float(x), readSimpleParam(path_inp, "gamma_DA").split(",")))  # convert to au
    sample_state = int(readSimpleParam(path_inp, "sample_state", default=0))
    ini_state    = int((readSimpleParam(path_inp, "init_state", default=0).split(","))[0])  # only pure state is supported
    kT           = float(readSimpleParam(path_inp, "temperature", default=0)) * temp_unit   # convert it to kT in au

    nsc          = int(readSimpleParam(path_inp, "nsteps", default=1))
    tau          = float(readSimpleParam(path_inp, "DT", default=0.001)) * time_unit        # convert to au

    # read from shift file
    df = pd.read_csv(path_shift)
    omega = df["omega_j/au"].to_numpy()
    shifts = np.zeros((nstates, nstates-1, N), dtype=float)
    for i in range(nstates):
        for a in range(nstates-1):
            shifts[i, a, :] = df[f"Sj_{a+1}{i+1}"] - df[f"Sj_{a+1}{sample_state+1}"]
    
    # write into TTDyn format
    params = {}

    params["qmodes"]    = qmodes
    params["nstates"]   = nstates
    ini_s = np.zeros((nstates, 2), dtype=float)
    ini_s[ini_state, 0] = 1.0
    params["ini_state"] = ini_s.tolist()
    params["kT"]        = kT

    params["nsc"]       = nsc
    params["tau"]       = tau
    params["occ"]       = occ
    params["mrk"]       = mrk

    params["mode"]      = mode
    if mode == "auto":
        params["mrk_step"] = mrk_step
        params["tau_step"] = tau_step
        params["tol"] = tol
        params["tau_check"] = tau_check
    
    eelec = np.zeros((nstates, nstates), dtype=float)
    for i in range(nstates):
        eelec[i, i] = epsilon[i]
    n = 0
    for i in range(nstates):
        for j in range(i+1, nstates):
            eelec[i, j] = gamma_DA[n]
            eelec[j, i] = gamma_DA[n]
            n += 1
    params["eelec"]     = eelec.tolist()

    params["freq"] = (nstates - 1) * omega.tolist()

    params["shift"] = shifts.reshape((nstates, qmodes)).tolist()

    return params


def writeTTDynParam2File(path_json, param, style="default"):

    if style == "default":
        with open(path_json, "w") as f:
            json.dump(param, f,
                      skipkeys=False, ensure_ascii=True, 
                      check_circular=True, allow_nan=True, 
                      cls=None, indent=4, separators=(',', ': '), 
                      sort_keys=False)
    elif style == "optimized":
        # style parameters
        indent = 4 * " "
        row_width = 5
        param_width = 20
        str_format = "\"{}\"".format
        param_format = lambda x: ("{:<%ds}"%(param_width)).format("\"{}\":".format(x))
        float_format = "{:>27.20e}".format
        # file parameters
        nstates = param["nstates"]
        qmodes = param["qmodes"]
        N = qmodes // (nstates - 1)
        with open(path_json, "w") as f:
            f.write("{\n\n")

            f.write(indent + param_format("jobname") + str_format(param["jobname"]) + ",\n")
            f.write(indent + param_format("description") + str_format(param["description"]) + ",\n")
            f.write("\n")

            f.write(indent + param_format("nstates") + str(param["nstates"]) + ",\n")
            f.write(indent + param_format("qmodes") + str(param["qmodes"]) + ",\n")
            f.write(indent + param_format("kT") + str(param["kT"]) + ",\n")
            f.write(indent + param_format("ini_state") + str(param["ini_state"]) + ",\n")
            f.write("\n")

            f.write(indent + param_format("nsc") + str(param["nsc"]) + ",\n")
            f.write(indent + param_format("tau") + str(param["tau"]) + ",\n")
            f.write(indent + param_format("occ") + str(param["occ"]) + ",\n")
            f.write(indent + param_format("mrk") + str(param["mrk"]) + ",\n")
            f.write("\n")

            f.write(indent + param_format("mode") + str_format(param["mode"]) + ",\n")
            if param["mode"] == "auto":
                f.write(indent + param_format("mrk_step") + str(param["mrk_step"]) + ",\n")
                f.write(indent + param_format("tau_step") + str(param["tau_step"]) + ",\n")
                f.write(indent + param_format("tol") + str(param["tol"]) + ",\n")
                f.write(indent + param_format("tau_check") + str(param["tau_check"]) + ",\n")
            f.write("\n")

            f.write(indent + param_format("eelec") + "[")
            for i in range(nstates):
                if i == 0:
                    head = "["
                    end  = "],\n"
                elif i == nstates-1:
                    head = indent + (param_width + 1) * " " + "["
                    end  = "]],\n"
                else:
                    head = indent + (param_width + 1) * " " + "["
                    end  = "],\n"
                f.write(head + ", ".join(map(float_format, param["eelec"][i])) + end)
            f.write("\n")
            
            f.write(indent + param_format("freq"))
            for a in range(nstates-1):
                for k in range(N):
                    if (a == 0 and k == 0):
                        head = "["
                        end  = ","
                    elif (a == nstates-2 and k == N-1):
                        head = ""
                        end  = "],\n"
                    else:
                        head = ""
                        end  = ","
                    if (k%row_width == row_width-1 and a == nstates-2 and k == N-1):
                        end += "\n"
                    elif (k%row_width == row_width-1):
                        end += "\n" + indent + (param_width + 1) * " "
                    elif (k%row_width != row_width-1 and k == N-1):
                        end += "\n" + indent + (param_width + 1) * " "
                    f.write(head + float_format(param["freq"][a*N+k]) + end)
                f.write("\n")
                if a != nstates-2:
                    f.write(indent + (param_width + 1) * " ")
            
            
            f.write(indent + param_format("shift") + "[")
            for i in range(nstates):
                for a in range(nstates-1):
                    for k in range(N):
                        if (a == 0 and k == 0):
                            head = "["
                            end  = ","
                        elif (i == nstates-1 and a == nstates-2 and k == N-1):
                            head = ""
                            end  = "]]"
                        elif (a == nstates-2 and k == N-1):
                            head = ""
                            end  = "],\n"
                        else:
                            head = ""
                            end  = ","
                        if (k%row_width == row_width-1 and a == nstates-2 and k == N-1 and i == nstates-1):
                            end += "\n"
                        elif (k%row_width == row_width-1 and a == nstates-2 and k == N-1):
                            end += ""
                        elif (k%row_width == row_width-1):
                            end += "\n" + indent + (param_width + 2) * " "
                        elif (k%row_width != row_width-1 and k == N-1):
                            end += "\n" + indent + (param_width + 2) * " "
                        f.write(head + float_format(param["shift"][i][a*N+k]) + end)
                    f.write("\n")
                    if (a != nstates-2):
                        f.write(indent + (param_width + 2) * " ")
                if (i != nstates-1):
                    f.write(indent + (param_width + 1) * " ")

            f.write("\n}")


    else:
        raise ValueError(f"TTDyn file style \"{style}\" is not supported")


if __name__ == "__main__":

    if args.type == "qc2tt":
        if args.model == "MSH":
            path_inp, path_shift = args.input_files[:2]
            path_out = args.output
            if args.jobname == None:
                jobname = os.path.splitext(os.path.split(path_inp)[-1])[0]
            else:
                jobname = args.jobname
            param_head = {}
            param_head["jobname"] = jobname
            param_head["description"] = f"MSH model, automatically translated from QCDyn input files: {os.path.abspath(path_inp)} and {os.path.abspath(path_shift)} on {time.ctime()}."
            param = readMSHParamFromQCDynInp(path_inp=path_inp, path_shift=path_shift,
                                             occ=args.occ, mrk=args.mrk,
                                             mode=args.mode,
                                             mrk_step=args.mrk_step, tau_step=args.tau_step,
                                             tol=args.tolerance, tau_check=args.tau_check)
            param = param_head | param
            writeTTDynParam2File(path_json=path_out, param=param, style="optimized")
        else:
            raise ValueError(f"model type \"{args.model}\" is not supported")
    elif args.type == "tt2qc":
        pass
    else:
        raise ValueError(f"Translation type \"{args.type}\" is not supported")
    



