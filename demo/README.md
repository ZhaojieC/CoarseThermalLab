# One temperature, two answers

You know how often state A occurs at equilibrium. After cooling, can you report a probability within five percentage points? Predict what will happen if you change only the temperature.

Run from this folder with Python and NumPy.

~~~sh
python demo.py
~~~

The program reads `laws.csv`, prints both extrapolations and writes `comparison.csv` in the working directory. Use `--out trial.csv` to keep a previous result. No training, network, random draws, GPU or other study files are needed. Tested in a clean folder on Linux x86-64 using Python 3.12.13 and NumPy 2.4.4. An existing Python environment was used. With another interpreter name use `python3 demo.py` on macOS/Linux or `py demo.py` on Windows. Neither Windows nor macOS was tested. NumPy can be installed with `python -m pip install numpy`.

## Try one change

The reference inverse temperature is β₀ = log(2). The ratio is β/β₀. A ratio above one cools the system. Hold the tolerance and observations fixed.

~~~sh
python demo.py --ratio 2 --out twice.csv
python demo.py --ratio 3 --out triple.csv
~~~

| Ratio | Model 1 | Model 2 | Midpoint | Largest error | Decision |
|---:|---:|---:|---:|---:|---|
| 1 | 0.500000 | 0.500000 | 0.5 | 0 | REPORT |
| 2 | 0.518519 | 0.481481 | 0.5 | 0.018519 | REPORT |
| 3 | 0.608000 | 0.392000 | 0.5 | 0.108000 | WITHHOLD |

At ratio 3 even the best single number misses one endpoint by more than 0.05. More precise measurements of the same moments cannot settle which law applies. Measure energy separately in A and B. With those conditional distributions you can reweight each state directly.

**Exercise.** Keep ratio 2. Your model predicts 0.54. Should you report it? Check with `python demo.py --ratio 2 --prediction 0.54`. The lower endpoint is 13/27, so the miss there is about 0.05852. The midpoint passes but this candidate fails. To change just the physical assumption, compare `python demo.py --ratio 2 --tolerance 0.03` with the same command plus `--support 0 6`. Expanding support changes the decision even though the two example predictions stay fixed.

## What the decision sees

A and B each have reference probability 1/2. Model 1 assigns A the plus law and B the minus law. Model 2 swaps them. Their total energy histogram is identical. In either state the reference mean energy is 1.5 and the mean squared energy is 3. These are exact population quantities. The hidden assignments are supplied to exhibit possible answers. The decision uses only state masses, the two moments and an independently justified energy interval, here [0,3].

For each state multiply its mass by the conditional mean of exp[−(β−β₀)E], then normalize. This is the direct baseline with the hidden laws revealed. The two-moment bounds in the manuscript instead bracket each factor and put opposite extremes on A and B. For these particular inputs the two models attain those bounds. REPORT requires both probability limits within the absolute tolerance of the candidate. WITHHOLD for a supplied candidate need not exclude a better candidate. If the width exceeds twice the tolerance, none works uniformly over the assumed moment class.

## Replace the inputs

Copy `laws.csv` to `trial.csv` and run `python demo.py --input trial.csv --support 0 3`. Use the exact header `energy,plus,minus` and one finite energy per row, with both conditional probabilities at β₀. Give each column nonnegative masses summing to one with matching first and second raw moments. Inputs are checked in double precision. Energies and inverse temperatures must use reciprocal units. Supply physical limits explicitly when changing the support. Never infer them from sample extrema.

As a working variant replace the plus column by 0.125, 0.375, 0.375, 0.125 in ascending energy order. The pair now need not attain the bounds. The decision allows all laws on the continuous support with those moments, without enforcing a fixed marginal histogram or discrete grid. As an invalid case change `--support 0 3` to `--support 0 2`. The last energy violates that assumption and the program exits with an error. Use moderate scales away from floating-point limits and decision ties.

## Independent check and scope

Run `python test_demo.py`. The check reconstructs integer multiplicities from reference probabilities and evaluates partition sums with exact fractions at integer ratios. It also tests heating, replacement data, invalid inputs, a poor candidate and looser support.

This is the analytic example in Fig. 3a,b. It does not simulate Fig. 1, learn the hidden gate, use a gamma bath or calculate statistical confidence. The 0.05 tolerance is a probability error budget. The experiment gives no guarantee for sample moments, unbounded spectra or a material outside these assumptions.

The original code uses the accompanying MIT license. The small `lesson.py` excerpt retains the CoarseThermalLab functions through `certify_prediction` unchanged. The example and tests use that API. No third-party software is bundled.
