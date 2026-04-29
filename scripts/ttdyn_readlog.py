#!/bin/python3

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def if_canceled(path, default=None):

    pattern = re.compile(r"(slurmstepd: error: \*\*\* .*?CANCELLED.*?\*\*\*)")
    with open(path, "r") as f:
        line = f.readline()
        while line != "":
            m = pattern.match(line)
            if m is not None:
                return m.group()
            line = f.readline()
    return default


def read_simple_param_from_log(path, param, default=None):

    pattern1 = re.compile(r".*?\"{}\":.*?\"(?P<{}>[\w\.+-]+)\".*".format(param, param))
    pattern2 = re.compile(r".*?{} .*?(?P<{}>[\w\.+-]+).*".format(param, param))
    with open(path, "r") as f:
        line = f.readline()
        while line != '':
            m1 = pattern1.match(line)
            m2 = pattern2.match(line)
            if m1 is not None:
                return m1.groupdict()[param]
            if m2 is not None:
                return m2.groupdict()[param]
            line = f.readline()
    return default


def read_normal_progress(path, default=None, *others, **param):

    result_format = (70*"="+"\n>>> Progress: {:.2f}% ({:f}/{:f}){}\n>>> Runtime:  {:.2f} hours, Estimated to Finish in {:.2f} days\n"+70*"=").format
    pattern = re.compile(r">>> time:.*?(?P<current_time>\d+\.\d+)/(?P<max_time>\d+\.\d+), runtime:.*?(?P<runtime>\d+\.\d+).*?")
    with open(path, "r") as f:
        lines = f.readlines()
        for i in range(1, len(lines)+1):
            m = pattern.match(lines[-i])
            if m is not None:
                mg = m.groupdict()
                ct = float(mg["current_time"])
                mt = float(mg["max_time"])
                rt = float(mg["runtime"])
                IC = if_canceled(path)
                if  IC is not None:
                    return result_format(100*ct/mt, ct, mt, f"({IC})", rt/60/60, rt/ct*(mt-ct)/60/60/24)
                else:
                    return result_format(100*ct/mt, ct, mt, "", rt/60/60, rt/ct*(mt-ct)/60/60/24)
    return default


def read_auto_progress(path, default=None, ifplot=False, ifsave=False, *others, **param):
    
    single_step_pattern1 = re.compile(r">>> time:.*?(?P<current_time>[\w\.]+)/(?P<max_time>[\w\.]+), rho00re \(tau=(?P<tau_1>[\w\.]+), mrk=(?P<mrk_1>[\w\.]+)\): (?P<rho00re_1>[\w\.]+), rho00re \(tau=(?P<tau_2>[\w\.]+), mrk=(?P<mrk_2>[\w\.]+)\): (?P<rho00re_2>[\w\.]+), rho00re \(tau=(?P<tau_3>[\w\.]+), mrk=(?P<mrk_3>[\w\.]+)\): (?P<rho00re_3>[\w\.]+), rho00re \(tau=(?P<tau_4>[\w\.]+), mrk=(?P<mrk_4>[\w\.]+)\): (?P<rho00re_4>[\w\.]+), runtime:.*?(?P<runtime>[\w\.]+) seconds")

    steps = []

    with open(path, "r") as f:
        line = f.readline()
        while line != "":
            m = single_step_pattern1.match(line)
            if m is not None:
                mg = m.groupdict()
                steps.append(mg.copy())
            line = f.readline()
    if len(steps) == 0:
        return default
    
    # extract mrk/tau/runtime of each time step to estimate trend by linear model
    times, progress, mrks, taus, runtimes = [], [], [], [], []
    for i in steps:
        times.append(float(i["current_time"]))
        progress.append(100*float(i["current_time"])/float(i["max_time"]))
        mrks.append(int(i["mrk_1"]))
        taus.append(float(i["tau_1"]))
        runtimes.append(float(i["runtime"]))

    if ifsave:
        data = pd.DataFrame()
        data["time"] = times
        data["mrk"] = mrks
        data["tau"] = taus
        data["runtime"] = runtimes
        data.to_csv("~mrk_tau_runtime.csv", index=False)

    x = np.linspace(0, 100, 100)
    plt.figure(figsize=(15, 4))
    # predict mrk
    plt.subplot(1, 3, 1)
    plt.xlabel("Progress %")
    plt.ylabel("mrk")
    plt.plot(progress, mrks, c="b", lw=3)
    y = lambda t: (mrks[-1]-mrks[0])/(progress[-1]-progress[0])*t + mrks[0]
    yx = y(x)
    pred_mrk = yx[-1]
    plt.plot(x, yx, c="b", lw=2, ls="--")
    # predict tau
    plt.subplot(1, 3, 2)
    plt.xlabel("Progress %")
    plt.ylabel("tau")
    plt.plot(progress, taus, c="r", lw=3)
    A = (1/taus[-1] - 1/taus[0]) / (progress[-1] - progress[0])
    b = 1/taus[-1] - A * progress[-1]
    y = lambda t: 1 / (A * t + b)
    yx = y(x)
    pred_tau = yx[-1]
    plt.plot(x, yx, c="r", lw=2, ls="--")
    # predict runtime
    plt.subplot(1, 3, 3)
    plt.xlabel("Progress %")
    plt.ylabel("Runtime / day")
    #plt.yscale("log")
    s2day = 1/60/60/24
    plt.plot(progress, np.array(runtimes)*s2day, c="k", lw=3)
    model = np.polyfit(progress, runtimes, 4)
    y = np.poly1d(model)
    yx = y(x)
    pred_runtime = yx[-1]
    plt.plot(x, y(x)*s2day, c="k", lw=2, ls="--")
    plt.tight_layout()
    
    if ifplot: 
        plt.savefig("~mrk_tau_runtime.png", dpi=300)
        

    # return results
    latest = steps[-1]
    IC = if_canceled(path)
    if IC is not None:
        result = f"""{70*"="}
>>> Progress: {100*float(latest["current_time"])/float(latest["max_time"]):.2f}% ({float(latest["current_time"]):f}/{float(latest["max_time"]):f}) ({IC})
>>> Runtime:  {float(latest["runtime"])/60/60:.2f} hours, Estimated to Finish in {(pred_runtime-float(latest["runtime"]))/60/60/24:.2f} days
>>> Numerical Parameters
    mrk {int(latest["mrk_1"]):^10} (est. {int(pred_mrk):^8})
    tau {float(latest["tau_1"]):^10} (est. {pred_tau:^8.4f})
{70*"="}"""
    else:
        result = f"""{70*"="}
>>> Progress: {100*float(latest["current_time"])/float(latest["max_time"]):.2f}% ({float(latest["current_time"]):f}/{float(latest["max_time"]):f})
>>> Runtime:  {float(latest["runtime"])/60/60:.2f} hours, Estimated to Finish in {(pred_runtime-float(latest["runtime"]))/60/60/24:.2f} days
>>> Numerical Parameters
    mrk {int(latest["mrk_1"]):^10} (est. {int(pred_mrk):^8})
    tau {float(latest["tau_1"]):^10} (est. {pred_tau:^8.4f})
{70*"="}"""

    return result



if __name__ == "__main__":

    import sys

    path = sys.argv[1]

    mode = read_simple_param_from_log(path, "mode")

    if mode == "normal":
        result = read_normal_progress(path)
        print(result)

    elif mode == "auto":
        ifplot = True if ("plot" in sys.argv[2:]) else False
        ifsave = True if ("save" in sys.argv[2:]) else False
        result = read_auto_progress(path, ifplot=ifplot, ifsave=ifsave)
        print(result)
        

