# TTDyn: A Tensor-Train (TT) Dynamical Program for Multistate Harmonic (MSH) Model 
- Version:   	0.2.2
- Developer: 	Hao Zeng
- Released at:	Oct 31, 2025

## Usage
```
module load TTDyn/0.2.2
TTDyn YourInput.json
```

### Input File
The input file is required as json file, with keywords and parameters formed one dictionary. A typical input file looks like
```
{
    "jobname":    "MSH_Ohmic_example",
    "description":"MSH model with 3 electronic states and 40 nuclear modes (expanded to 40 modes), V12=V23=100cm-1, V13=10cm-1, epsilon=(100cm-1, -100cm-1, 0), temp=300K=0.00095au",

    "qmodes":     40,
    "nstates":    3,
    "ini_state":  [[1, 0], [0, 0], [0, 0]],
    "kT":         0.00095,
    
    "nsc":        420,
    "tau":        100,
    "mrk":        20,
    "occ":        20,
    
    "eelec":      [[4.556381992e-4,  4.556381992e-5, 4.556381992e-6],
                   [4.556381992e-5, -4.556381992e-4, 4.556381992e-5],
                   [4.556381992e-6,  4.556381992e-5,              0]],

    "bath":       "Ohmic_GQME",
    "Er":         [[4.556381992e-4,            0.0],
                   [2.278190996e-4, 3.945942554e-4],
                   [           0.0,            0.0]],
    "omega_c":    2.0,
    "omega_max":  10.0

}
```

- `jobname` will be used for output file name as `<jobname>.csv`.
- `description` is not a must but typcially needed for your job and model.
- `qmodes` is number of degrees of freedom (DOF) for all nuclear modes, which should include extended space, equal to N*(F-1) for MSH model.
- `nstates` is number of electronic states, equal to F.
- `ini_state` is for initial electronic state index or wavepacket components. When applying index, it should be integar with 0, ..., (F-1); when applying wavepacket components, it should be a 2-layer list, first layer should be the expansion coefficent for each state, and second layer for real and imaginary part of the complex coefficients.
- `kT` is temperature multiply Boltzmann constant (in au).
- `nsc` is number of dynamical steps, should be integar.
- `tau` is time step length, can be float or integar.
- `mrk` is the max TT rank, should be integar.
- `occ` is the basis number for occupation number representation, should be integar.
- `eelec` is the full electronic energy matrix, including vertical energy and coupling (in au).
- `bath` is the spectral density shape combined with discretization technique, now supporting Ohmic, Ohmic_GQME, remove this keyword or let it be "None" for manual discrete bath.
- `Er` is actually shift matrix rather than reorganization energy, the default nuclear state is always at all-zero, disabled for `"bath" = "None"`.


