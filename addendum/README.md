# Matched calibration and weight moments

## Minimal script setup

Run every command here from the [repository root](../README.md), the folder containing classroom.py. No PYTHONPATH setting or extra checkout is needed. With an activated Python 3.12 environment, install just NumPy for the classroom. Add SciPy before using the CSV command or importing tilt. Even the CSV help screen imports SciPy.

~~~sh
python -m pip install numpy==2.4.4
python classroom.py
python -m pip install scipy==1.17.1
python own_data.py --help
~~~

The supplied [sample.csv](sample.csv) has these four illustrative rows for checking the interface.

~~~csv
x_length,x_angle,energy,event
0.2,1.2,0,0
0.4,0.7,1,0
1.4,0.3,1,1
1.6,1.1,2,1
~~~

~~~sh
python own_data.py addendum/sample.csv --beta0 1 --beta 1.6931471805599454
~~~

The inverse temperature change is Δβ = ln 2. The direct relative weights are 1, 1/2, 1/2 and 1/4. The event occupies the last two rows, so its probability estimate is 1/3 and the effective count is 3.24. The command also fits a small spectrum. Its output can vary with optimization. Real inputs need equilibrium rows, consistent feature definitions, a common energy zero and a separate assessment of dependence and overlap. Notebook and full research dependencies are listed separately in the release.

The minimal setup was tested on Linux x86-64 with CPython 3.12.0 and the versions above. Windows and macOS remain untested. No plotting or notebook packages are required for these commands.

## Reproduce only the matched comparison

The original models and data come from [baseline revision 70d96bc](https://github.com/ZhaojieC/CoarseThermalLab/tree/70d96bcf8f6732a6dc242d4031ef8c02286e664c). The necessary files are included in this checkout. Use a disposable copy if you wish to preserve the included [paired records](matched.csv) and [summaries](summary.csv). With NumPy and SciPy installed, run the following from the root.

~~~sh
python -m unittest -v addendum.test_local
python -m addendum.local_pilot
~~~

The unit tests check a six-point neighbourhood against a direct two-equation solve, ties, identical channels, the overflow transformation, interval expansion and refusal. The full command writes addendum/matched.csv and addendum/summary.csv. It regenerates only the reference inputs needed by the new estimator and reads [gates.csv](../results/gates.csv) and [calibration.csv](../results/calibration.csv) for the existing predictions. It does not optimize any model or run reproduce.py. Keep the supplied results folder intact.

- Training uses seeds 12000 through 12023 with 4096 radius and total energy pairs per seed at inverse temperature 1. The 8192 calibration pairs for a seed use its index plus 20000. Both pilots use the same radial contribution, gap, row probabilities and bin boundaries.
- local, tanh, cubic and direct are contact predictions. The suffix err is absolute error against truth. alternative is the perturbed truth. At 0.55 it rounds to 1 in binary64. The suffix var is the variance of the unrounded signed score. This variance and cap repeat across queries and count only once per training sample. cap counts nonzero neural optimizer statuses. The local estimator has no iterative optimization.
- For local, tanh and half the suffix support checks the same neural point against each calibration interval. own checks the local point against its own interval. false counts nominally supported predictions that miss the alternative truth. both requires nominal support and actual error within tolerance for both constructed systems. Those last two outcomes use oracle truths for evaluation. They are unavailable at deployment.
- summary.csv averages numerical outcomes, totals statuses and decisions, and gives paired local minus neural differences with pointwise 95% t intervals. wins counts strictly negative differences. No multiplicity correction. Only 24 units are independent.
- physical_interval(lo, hi) returns the full probability range by default. Pass externally justified positive bounds on the true to nominal conditional tilt ratio as a pair to narrow it. An exact nominal model permits (1,1). Sample extrema and observed effective counts are insufficient.

## A five-minute exercise without dependencies

Predict what happens to a truncated raw weight second moment when the stretch cutoff doubles. Run the following with Python 3. Change only the target inverse temperature.

~~~sh
python -I -S addendum/boundary.py
python -I -S addendum/boundary.py --beta 0.51
~~~

At 0.50 the numerator is an area and quadruples. At 0.51 a positive residual inverse temperature makes the integral converge. Four chosen configurations give weight fractions above 0.9 in both cases. The finite event estimate stays in [0,1] even when the underlying weight variance is infinite. This example does not establish uncertainty for correlated trajectories.
