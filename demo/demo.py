"""Two equilibrium models agree at one temperature. Should we predict at another?"""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from lesson import (bounded_energy_bounds, certify_prediction,
                    event_probability_bounds, raw_moments, transfer_factor)

BETA0 = math.log(2)
DEFAULT = Path(__file__).with_name("laws.csv")


def load(path, support):
    """Read two exact conditional laws at beta0. The support is an assumption."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != ["energy", "plus", "minus"]:
            raise ValueError("Expected energy,plus,minus")
        rows = np.asarray([list(map(float, row)) for row in reader], dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 3 or not np.isfinite(rows).all():
        raise ValueError("Supply finite triples with at least one row")
    e, plus, minus = rows.T
    low, high = support
    if not (math.isfinite(low) and math.isfinite(high) and low < high
            and np.all((low <= e) & (e <= high))):
        raise ValueError("Energies must lie inside a finite declared support")
    if len(set(e)) != len(e):
        raise ValueError("Combine repeated energy levels first")
    for p in (plus, minus):
        if np.any(p < 0) or abs(math.fsum(p) - 1) > 1e-13:
            raise ValueError("Each law needs nonnegative probabilities summing to one")
    # At reference, A and B each have mass 1/2. Swapping leaves the marginal intact.
    moments = [raw_moments(e, p, 2) for p in (plus, minus)]
    if not np.allclose(*moments, rtol=1e-13, atol=1e-13):
        raise ValueError("These models are distinguishable by the reference moments")
    return e, plus, minus, moments[0]


def compare(inputs, ratio, support, tolerance, prediction=None):
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Use a finite, positive inverse temperature ratio")
    if not 0 <= tolerance <= 1 or (prediction is not None and not 0 <= prediction <= 1):
        raise ValueError("Prediction and tolerance must lie in [0,1]")
    e, plus, minus, moments = inputs
    beta = BETA0 * ratio
    d = beta - BETA0
    # The decision sees only moments and physical support, never the hidden laws.
    lo, hi = bounded_energy_bounds(*support, *moments[1:], d)
    bounds = event_probability_bounds([.5, .5], [lo, lo], [hi, hi], [True, False])
    midpoint = float(bounds.mean())
    if prediction is None:
        prediction = midpoint
    risk, ok = certify_prediction(prediction, bounds, tolerance)
    # Reveal the two hidden laws after making the decision.
    f = transfer_factor(e, plus, d)
    g = transfer_factor(e, minus, d)
    p1, p2 = f/(f+g), g/(f+g)
    if not all(math.isfinite(x) and bounds[0]-1e-12 <= x <= bounds[1]+1e-12
               for x in (p1, p2)):
        raise ArithmeticError("Check input scaling and moment feasibility")
    return dict(ratio=ratio, beta=beta, model1=p1, model2=p2, lower=bounds[0],
                upper=bounds[1], prediction=prediction, worst_error=risk,
                tolerance=tolerance, decision="REPORT" if ok else "WITHHOLD")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    parser.add_argument("--support", nargs=2, type=float, default=(0., 3.), metavar=("LOW", "HIGH"))
    parser.add_argument("--ratio", nargs="+", type=float, default=[1., 2., 3.],
                        help="Target beta divided by reference beta")
    parser.add_argument("--tolerance", type=float, default=.05)
    parser.add_argument("--prediction", type=float, help="Fixed candidate instead of midpoint")
    parser.add_argument("--out", type=Path, default=Path("comparison.csv"))
    args = parser.parse_args()
    try:
        if args.input.resolve() == args.out.resolve():
            raise ValueError("Choose an output file distinct from the input")
        with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
            inputs = load(args.input, args.support)
            rows = [compare(inputs, k, args.support, args.tolerance, args.prediction)
                    for k in args.ratio]
        with args.out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    except (ValueError, ArithmeticError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Reference beta = {BETA0:.6f}. A and B each have mass 1/2.")
    print("Shared conditional mean and second raw moment:", *inputs[3][1:])
    print("Physical support:", *args.support, "  Absolute tolerance:", args.tolerance)
    print(" ratio     beta    model1    model2  prediction  worst error   decision")
    for r in rows:
        print("{ratio:6g} {beta:8.5f} {model1:9.6f} {model2:9.6f} "
              "{prediction:11.6f} {worst_error:12.6f}   {decision}".format(**r))
    print("If withheld, resolve energy by state or justify a tighter physical bound.")


if __name__ == "__main__":
    main()
