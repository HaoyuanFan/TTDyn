# Manual for TTDyn
- Version: 	0.2.2
- Author: 	Hao Zeng
- Released at: 	Apr 29, 2026

## File Structure
- `Code/main_read.py` is the main program.
- `Code/tt_operator.py` includes the tensor-train operator construction tools.
- `Code/spectral_density.py` includes the discretized spectral density functions.
- `Code/read_param.py` is for parameter reading functions.
- `example` includes the examples for TTDyn.
- `scripts` includes some useful tools for TTDyn.
- `bin` includes the pseudo-excutable files for TTDyn and those scripts.

## Keywords

### For Modeling
- `nstates`: `int`, no default. Number of electronic states $F \geq 1$.
- `qmodes`: `int`, no default. Number of all nuclear modes, including extended space modes. It should be $N(F-1)$ for standard MSH model, where $N$ is the number of natural nuclear modes.
- `occ`: `int`, no default. Number of basis $N_\mathrm{occ}$ for occupation number representation. It is universal for all nuclear modes in current version.
- `beta`: `float` or `int`, no default, it will override `kT` keyword. Inverse temperature $\beta = 1 / k_\mathrm{B}T > 0$, in atomic unit. This keyword does not support TT-KSL propagation.
- `kT`: `float` or `int`, default to be 0, it can be overrided by `beta` if it exists. Temperature multiply with Boltzmann constants in atomic unit, $k_\mathrm{B}T \geq 0$. TT-KSL is applied when equal to zero while TT-TFD is applied when greater than zero.
- `ini_state`, `int` or `list`, no default. Initial electronic state $\hat{\sigma}(0) = |\phi(0)\rangle\langle\phi(0)|$. It can be assigned in two ways: (1) index mode for `int` ($i = 0, \cdots, F-1$), let simulation start from specific pure state $|i\rangle\langle{i}|$; (2) wavepacket mode for `list`, it requires list shape of (F, 2), for each first-layer element, they will carry the expansion coefficient $phi_i(0) = \langle{i}|\phi(0)\rangle$, and the second-layer elements denotes the real and imaginary part for the coefficients.
- `eelec`, `list`, no default. Electronic energy matrix $\hat{H}_\mathrm{S} = \sum_{i=1}^F \varepsilon_i |i\rangle\langle{i}| + \sum_{i \neq j}^F \Gamma_{ij} |i\rangle\langle{j}|$, which is consisted by diagonal vertical shifts and off-diagonal couplings, shape (F, F) is required. Only real elements are supported now.
- `bath`, `str`, default is None, current options: "Ohmic", "Ohmic_GQME", "None". Control the spectral density type (including discretization scheme), None for manually discretized input. 
    - "Ohmic" will require keywords: `omega_c`, `Er`. Here, `Er` can be overrided by `eta` only for $F = 2$.
    - "Ohmic_GQME" will require keywords: `omega_c`, `omega_max`, `Er`. `Er` can be overrided by `eta` for $F = 2$ too.
    - "None" will require keywords: `freq`, `shift` or `ck`. Here `shift` has higher priority than `ck`.
- `omega_c`, `int` or `float`, no default. Cutoff frequency for Ohmic spectral density, $\omega_c$.
- `omega_max`, `int` or `float`, no default. Maximum frequency for GQME-type discretized Ohmic spectral density.
- `Er`, `list`, no default. PES shift matrix $\mathbf{A}_b$ rather than reorganization energies. It should have shape of (F, F-1). The detailed definition can be seen in [J. Chem. Phys. 163(2), 024131 (2025)].
- `eta`, `int` or `float`, no default. Kondo parameter $\xi$ for amplitude of Ohmic bath. It can override `Er` only in two-state ($F = 2$) case.
- `shift`, `list`, no default, should be in shape of (F, N*(F-1)), can override `ck`. Equilibrium positions $S_{a,j}^{(X)} = S_j^{(aX)}$ for $j$th nuclear mode in $a$th subspace on $X$th electronic state. Here, the subspace index $a$ is contracted with $j$ to have a shape of $N(F-1)$.
- `ck`, `list`, no default, same shape as shift. System-bath coupling coefficients $c_{a,j}^{(X)} = \omega_j^2 S_{a,j}^{(X)}$. When using this type of input, the diagonal elements for electronic energy matrix should be updated as $\varepsilon_i \rightarrow \varepsilon_i + \sum_{a=1}^{F-1} \sum_{j=1}^N \frac{1}{2} \omega_j^2 [S_{a,j}^{(i)}]^2$ due to the system-bath partition.

### For Numerical Simulation
- `recover`: `bool` or `str`, default is False. Control whether to recover from checkpoint file, False for not recover, arbitrary string input willenable the function, the string will be loaded as the file location of the checkpoint file.
- `chk_freq`: `int`, default is 10. The frequency for saving checkpoint file, which is counted by dynamical steps.
- `jobname`: `str`, no default. The jobname, will be used in determining name of output file "<jobname>.RDM.csv" and checkpoint file "<jobname>.chk".
- `tau`: `float` or `int`, no default. Time step length for simulation, acting as initial time step length and saving step length for "auto" mode, in atomic unit.
- `nsc`: `int`, default is 1. Number of time steps, overall simulation length is (nsc*tau).
- `mrk`: `int`, no default. Maximum TT rank used for TT-KSL propagation, acting as initial value when in "auto" mode.
- `mode`: `str`, possible options: "normal", "auto", and "3RF".
    - "normal" denotes normal propagation with fixed maximum TT rank and fixed time step length. No special keywords for it.
    - "auto" denotes self-adapative algorithm, where maximum TT rank and time step length are automatically converge with population difference as criterion. The detailed scheme is written in [J. Chem. Phys. 163(2), 024131 (2025)]. The current output is the highest-level calculation so to ensure continuity. It has unique keywords: `mrk_step`, `tau_step`, `tol`, and `tau_check`.
    - "3RF" denotes third-order response function, it is used only for generating third-order optical response function $S^{(3)}(t_1, t_2, t_3)$. It has unique keywords: `tau_3RF` for time grid points. (This function is not well confirmed.)
- `mrk_step`: `int`, default is 5. Step length for each maximum TT rank increase in self-adaptive algorithm, $r_\mathrm{max} \rightarrow r_\mathrm{max} + <mrk_step>$. It is chosen by the system and time step, default value is fine unless it increase every step in your simulation.
- `tau_step`: `int`, default is 2. Step length for each time step length decrease in self-adaptive algorithm, $\tau \rightarrow \tau / <tau_step>$. It share similar property as `mrk_step`, typically fine to be 2.
- `tau_check`: `int`, default is 20. Control the time step intervel between two check of time step convergence. It can be chosen as $1, 2, \cdots$, reducing the check frequency can save some computational cost as time step won't decrease that fast unless the initial guess is too wrong.
- `tau_3RF`: `list`, default to be [[0, 1, 1], [0, 1, 1], [0, 1, 1]]. Time grid points. It has fixed shape of (3, 3), each first-layer element account for $t_1$, $t_2$, and $t_3$ time axis grid, respectively. In each element, there are three integar numbers representing the index of starting value, ending value, and interval. The time grids will be determined by `list(range(tau_3RF[i][0], tau_3RF[i][1], tau_3RF[i][2]))`. Note that these are time step index, multiply with `tau` will be the true time value.
- `save_style`: `str`, default is "Hao", possible options: "Hao" and "QCDyn". These two choices have different RDM index style:
    - "Hao" corresponds to "underscore"-type in QCDyn (version >= 0.5): "sigma_<i>_<j>_real" and "sigma_<i>_<j>_imag". This is recommended as "QCDyn"-type output will encounter representation problem.
    - "QCDyn" corresponds to "compact"-type in QCDyn (version >= 0.5, default type for all versions of QCDyn): "rho<i><j>re" and "rho<i><j>im".
- `TCFs`: `list`, default is []. Time correlation functions, possible options: "1-time_correlation_function", "autocorrelation_function", "3RF_R1", "3RF_R2", "3RF_R3", and "3RF_R4".
    - "1-time_correlation_function" is for generating the $J(t) = \mathrm{Tr}\Bigg[ \hat{\mu} e^{-i\hat{H}t/\hbar} \hat{\mu}\hat{\rho}(0) e^{i\hat{H}t/\hbar} \Bigg]$ for obtaining first-order optical response function $S^{(1)}(t) = -\frac{2}{\hbar} \mathrm{Im} J(t)$. It is only allowed in "normal" mode. Keyword `dipole` is needed for this option. The output will be in the same file as RDM output, with labels as "J1_real" and "J1_imag".
    - "autocorrelation_function" is for generating autocorrelation function $C(t) = \langle \Psi(0) | \Psi(t) \rangle$ so to approximate linear absorption spectra. It is output in the same file as RDM output, with labels as "C(t)_real" and "C(t)_imag".
    - "3RF_R1", "3RF_R2", "3RF_R3", and "3RF_R4" are exclusive options for outputing the components $R_i(t_1, t_2, t_3)$ for third-order optical response function $S^{(3)}(t_1, t_2, t_3) = \sum_{i=1}^4 R_i(t_1, t_2, t_3)$. Only one of them will be enabled in "3RF" mode, the priority in descending order: R1, R2, R3, R4. Their output files are different from the RDM output, their name will be "<jobname>_3RF_R<i>", where the labels are "3RF_R<i>_real" and "3RF_R<i>_imag". The detailed definition for them: $R_1(t_1, t_2, t_3) = \mathrm{Tr}\bigg[ \hat{d}(t_1) \hat{d}(t_1 + t_2) \hat{d}(t_1 + t_2 + t_3) \hat{d}(0) \hat{\rho}(0) \bigg]$, $R_2(t_1,t_2, t_3) = \mathrm{Tr}\bigg[ \hat{d}(0) \hat{d}(t_1 + t_2) \hat{d}(t_1+ t_2 + t_3) \hat{d}(t_1) \hat{\rho}(0) \bigg]$, $R_3(t_1,t_2, t_3) = \mathrm{Tr}\bigg[ \hat{d}(0) \hat{d}(t_1) \hat{d}(t_1+ t_2 + t_3) \hat{d}(t_1 + t_2) \hat{\rho}(0) \bigg]$, $R_4(t_1,t_2, t_3) = \mathrm{Tr}\bigg[ \hat{d}(t_1 + t_2 + t_3) \hat{d}(t_1 + t_2) \hat{d}(t_1) \hat{d}(0) \hat{\rho}(0) \bigg]$.
- `dipole`: `list`, no default. Dipole momenet operator, it is assumed as an electronic operator in this program. It should be in shape of (F, F), only real number is supported now. It is used both for "1-time_correlation_function" and "3RF"s.
- `ifFullTFD`: `bool`, default is False. The thermofield dynamics (TFD) is only applied to nuclear modes in traditional algorithm, i.e., `ifFullTFD = False`. When it is set to True, an extended Hilbert space will be applied to electronic degree of freedom. (Note that this function is still in test).



