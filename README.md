# CoarseThermalLab

Can you predict a new equilibrium from the mean energy alone? Start with a spring, try a counterexample and then inspect a chain with hidden energy fluctuations.

Software author: Zhaojie Chai. The project repository is [CoarseThermalLab](https://github.com/ZhaojieC/CoarseThermalLab). The MIT license covers original project code only. Third-party software and non-code materials are outside that grant. All supplied examples are synthetic.

## Can one prediction cover both models?

The [standalone CPU demo](demo/README.md) needs only Python and NumPy. From the repository root, run

~~~sh
python demo/demo.py
python demo/demo.py --ratio 3 --out triple.csv
python demo/test_demo.py
~~~

The first command writes `comparison.csv` in your working directory. The second sets the inverse temperature to three times its reference value. The two models agree on the reference observations but predict 0.608 and 0.392. No single probability is within 0.05 of both. Try `--ratio 2` or replace the conditional laws in a copy of [laws.csv](demo/laws.csv).

This four-level example uses exact population moments and known energy bounds. It extends the moment exercise in `classroom.py`. The independent [demo folder](demo/) was added after the baseline and matched-analysis snapshot `3af5a81`. It runs without fitting a model or regenerating the chain results.

## Can three springs agree and still be wrong?

Try the [OpenMM static force tutorial](tutorials/openmm/README.md) or start with its [two-page lesson](tutorials/openmm/LESSON.pdf). It extends the examples available in revision f7ea593. From the repository root, use a separate activated Python 3.12 environment for this exercise.

~~~sh
cd tutorials/openmm
python -m pip install --only-binary=:all: -r requirements.txt
python lesson.py
python lesson.py --bias -15 --output softer
python checks.py --notebook
~~~

At 0.30 nm a shared stiffness shift changes the mean force error from 1 to 4 kJ/mol/nm while the spread stays at 1.414 kJ/mol/nm. Each candidate is evaluated at fixed coordinates. No trajectory is integrated or model trained. The notebook check runs locally. Return to the repository root and your original environment for the other exercises.

## Quick paths

Run all commands from the repository root, the folder containing this README. See the [minimal setup and matched comparison](addendum/README.md) for the four-row CSV, expected answers and a guide to the tables.

- **No dependencies** — Run `python -I -S addendum/boundary.py` to explore why a finite sample can hide infinite weight variance.
- **NumPy only** — Run `python classroom.py` for the spring and moment exercises.
- **NumPy and SciPy** — In a disposable copy, reproduce just the matched analysis with the two commands below. These read the supplied baseline tables and replace the two tables in `addendum/`. No previous neural fit is run.

~~~sh
python -m unittest -v addendum.test_local
python -m addendum.local_pilot
~~~

## First 5–10 minutes

Start in the folder containing this README. With the dependencies installed, exercises run offline with no credentials or data downloads. The time is a suggested lesson length, untested in class.

1. Predict how a stiffer spring changes the hidden energy and statistical weight. Run **Temperature_lab.ipynb** in order.
2. Change only the inverse temperature shift. Inspect the shaded range and compare a neural spectrum with an exact histogram.
3. Swap the state names, add a common energy shift and check the worked solution.
4. The script **classroom.py** needs only NumPy. The notebook also uses SciPy and Matplotlib.

### Linux or macOS

From the parent directory, using the proposed folder name:

~~~sh
cd CoarseThermalLab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r notebook-requirements.txt
python classroom.py
python run_lab.py
python -m jupyterlab Temperature_lab.ipynb
~~~

### Windows PowerShell

~~~powershell
Set-Location .\CoarseThermalLab
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r notebook-requirements.txt
.\.venv\Scripts\python.exe classroom.py
.\.venv\Scripts\python.exe run_lab.py
.\.venv\Scripts\python.exe -m jupyterlab Temperature_lab.ipynb
~~~

Installation can require a package index. With an existing environment, skip setup and use its interpreter. The editor is optional. **run_lab.py** uses a fresh local kernel, checks answers and the inline plot, and leaves the notebook source unexecuted.

Tested on Linux x86-64 with Python 3.12.13, NumPy 2.4.4, SciPy 1.17.1, Matplotlib 3.10.9 and pandas 3.0.2. Automated execution used nbclient 0.11.0, nbformat 5.11.1, ipykernel 7.4.0 and matplotlib-inline 0.2.1. Interactive JupyterLab, Windows, macOS and other version combinations are untested. Dependency lower bounds are suggestions. The clean-directory check used an existing environment.

## Bring your own reference ensemble

Use a numeric CSV with one equilibrium configuration per row. The column **energy** holds the total microscopic configurational energy, **event** a binary label defined by the coarse structure and one or more **x_** columns the coarse features. See **example.csv**. Keep the mapping, reference inverse temperature and microscopic energy zero fixed across rows. Use reciprocal energy units for beta so beta times energy is dimensionless.

~~~sh
python own_data.py example.csv --beta0 0.6931471805599453 --beta 1.3862943611198906
~~~

The direct answer is 14/27. The neural estimate depends on the grid and optimization. Investigate nonzero optimizer status. A common energy offset is harmless. Never recenter energies independently for different states.

### Python API

Run from this folder or put the modules beside your own script.

~~~python
import numpy as np
from tilt import Spectrum, weights

data = np.genfromtxt("example.csv", delimiter=",", names=True)
x = data["x_state"][:, None]
energy = data["energy"]
event = data["event"].astype(bool)
delta = np.log(2.0)
model = Spectrum(x, energy, levels=np.arange(4.), seed=200)
mass = model.mass(x)
log_weights = model.logfactor(x, delta)
prediction = model.probability(x, event, delta)
w, effective_count = weights(energy, delta)
print(prediction, w @ event, effective_count)
~~~

The first axis indexes observations. The optional **reference** argument to **probability** supplies normalized masses on a new feature grid. The default is the empirical distribution of the supplied rows. Grid extrema are numerical choices, not physical support. Real trajectories require an independent analysis of dependence.

For two raw moments use **lesson.bounded_energy_bounds(a,b,mean_e,second_e,delta)** with verified support. The fourth argument is the mean of the squared energy. Combine results using **lesson.event_probability_bounds(p0,lower,upper,mask)**. These are population bounds. Plugging in sample moments does not give a confidence interval. **lesson.certify_prediction** evaluates the largest endpoint distance.

**audit_gate.py** assumes an additive bath with a known channel. **transfer.py** estimates the channel from independent reference-only conditional residual samples. Its learner receives radius, total energy and two arrays of bin indices for the two pure states. No known-channel certificate applies to that estimate.

## Reproduction

Use a disposable copy to preserve the supplied tables. The final command regenerates the baseline results and figures, including the channel and trimer tests. The matched comparison has its own commands above and uses the supplied baseline tables. It overwrites matching outputs. No GPU is used.

~~~sh
python -m pip install -r requirements.txt
python lesson.py
python -m unittest -v
python reproduce.py
~~~

| Source | Role |
|---|---|
| lesson.py, classroom.py | Harmonic example, sharp moments and eight tests |
| test_controls.py | Independent LP, recursion, gauge, geometry and channel tests |
| tilt.py, systems.py | Conditional spectrum API and independent draws |
| study.py | Matched point estimates, moment bounds and validation |
| audit_gate.py | Hidden excitation and independent calibration |
| stress.py | Optimization, larger audit and chain length checks |
| transfer.py | Additional reference-only channel estimation |
| anharmonic.py, trimer_plot.py | Time integration, paired comparisons and supplementary figure |
| summarize.py, figures.py | Summaries and plots from existing tables |

See **RESULTS.md** for the evidence map. AI assistance was used for mathematical development, code, analysis, plotting scripts and documentation. No validated educational or clinical efficacy is claimed.

## Optional research exercise with correlated samples

From the same folder, run only the second command to plot the supplied tables. Use both commands in a disposable copy to regenerate just the pinned trimer on one CPU thread. The notebook and CSV example are independent of this exercise.

~~~sh
python anharmonic.py
python trimer_plot.py
~~~

Three beads are linked by two springs with potential u²/2 + u⁴/4. The first bead is fixed. Each fit uses 4096 correlated observations of terminal distance and potential energy at inverse temperature 1. The target temperatures and numerical integrals serve only for validation. The script calls the same Spectrum and weights API as the introductory example. It creates results/trimer_*.csv. The plot goes to figures/trimer.pdf and figures/trimer.png.

Try reading trimer_scores.csv before looking at the plot. At inverse temperature 0.5, does a weight fraction above 0.5 guarantee a finite second moment? The squared Boltzmann weight cancels the entire reference density on an infinite configuration space. The finite-sample fraction misses that divergence. Never use the empirical grid endpoints as physical bounds.


## Software citation and reuse

Use the [citation file](CITATION.cff) with the commit identifier of your copy. The project code, including the code cells of the [teaching notebook](Temperature_lab.ipynb), is available under the [MIT License](LICENSE). This software license does not grant rights to third-party materials or to any separate research article. The included numerical tables describe model systems.
