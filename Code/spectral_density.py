
import numpy as np
from math import sqrt, exp, log


# Ohmic bath
#from P. L. Walters, T. C. Allen, N. Makri. J. Comput. Chem. 2017, 38, 110–115. https://onlinelibrary.wiley.com/doi/full/10.1002/jcc.24527
def Ohmic(N, eta, omega_c, hbar=1):
    w, c0, c1 = [], [], []
    for i in range(1, N+1):
        wj = omega_c * log(N / (N - i + 0.5))
        cj = sqrt(hbar * eta * omega_c * wj / N)
        w.append(wj)
        c0.append(cj)
        c1.append(-cj)
    return w, [c0, c1]

# Ohmic bath with GQME-type dicretization process
def Ohmic_GQME(N, eta, omega_c, omega_max, hbar=1):
    w, c0, c1 = [], [], []
    omega_0 = (omega_c * (1 - exp(-omega_max / omega_c)) / N)
    w0c = omega_0 / omega_c
    for j in range(1, N+1):
        wj = -omega_c * log(1 - j * w0c)
        cj = sqrt(eta * hbar * omega_0) * wj
        w.append(wj)
        c0.append(cj)
        c1.append(-cj)
    return w, [c0, c1]


# here Er is actually the shift vector but not real reorganization
def Ohmic_MSH(N, nstates, Er, omega_c):
    w, shifts = [], [[] for i in range(nstates)]
    for j in range(1, N+1):
        wj = omega_c * log(N / (N - j + 0.5))
        w.append(wj)
    for i in range(nstates):
        for a in range(nstates-1):
            for k in range(N):
                shifts[i].append(Er[i][a] * np.sqrt(2 / N) / w[k])
    return (nstates-1)*w, shifts

# Er = [[Er_{0, (1)}, Er_{0, (2)}], [Er_{1, (1)}, Er_{1, (2)}], [Er_{2, (1)}, Er_{2, (2)}]]
# here Er is actually the shift vector but not real reorganization
def Ohmic_GQME_MSH(N, nstates, Er, omega_c, omega_max):
    w, shifts = [], [[] for i in range(nstates)]
    omega_0 = (omega_c * (1 - exp(-omega_max / omega_c)) / N)
    w0c = omega_0 / omega_c
    for j in range(1, N+1):
        wj = -omega_c * log(1 - j * w0c)
        w.append(wj)
    coef = (1 - np.exp(-omega_max / omega_c))
    for i in range(nstates):
        for a in range(nstates-1):
            for k in range(N):
                shifts[i].append(Er[i][a] * np.sqrt(2 * coef / N) / w[k])
    return (nstates-1)*w, shifts