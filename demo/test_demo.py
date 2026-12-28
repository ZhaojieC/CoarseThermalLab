"""Independent canonical sums and tests. Run python test_demo.py."""
import csv
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from demo import DEFAULT, compare, load

SUPPORT = (0., 3.)


class Checks(unittest.TestCase):
    def setUp(self):
        self.data = load(DEFAULT, SUPPORT)

    def test_direct_partition_sums(self):
        # Reconstruct integer microscopic multiplicities at beta0 = log(2).
        # No moment-bound or transfer routine is used to obtain these targets.
        with DEFAULT.open() as src:
            rows = list(csv.DictReader(src))
        def mass(column, ratio):
            total = Fraction()
            for row in rows:
                e = int(row["energy"])
                multiplicity = 4 * Fraction(row[column]) * 2**e
                self.assertEqual(multiplicity.denominator, 1)
                total += multiplicity * Fraction(1, 2)**(ratio*e)
            return total
        for k in (1, 2, 3, 4):
            a, b = mass("plus", k), mass("minus", k)
            p = a/(a+b)
            q = 1-p
            print(f"ratio={k}, direct canonical probabilities {p}, {q}")
            result = compare(self.data, k, SUPPORT, .05)
            for key, target in [("model1", p), ("model2", q), ("lower", q), ("upper", p)]:
                self.assertAlmostEqual(result[key], float(target), places=13)
            risk = abs(p - Fraction(1, 2))
            self.assertAlmostEqual(result["worst_error"], float(risk), places=13)
            self.assertEqual(result["decision"], "REPORT" if risk <= Fraction(1,20) else "WITHHOLD")

    def test_bad_prediction_and_precision(self):
        self.assertEqual(compare(self.data, 2, SUPPORT, .05, .54)["decision"], "WITHHOLD")
        self.assertEqual(compare(self.data, 2, SUPPORT, .01)["decision"], "WITHHOLD")
        self.assertEqual(compare(self.data, 1, SUPPORT, 0.)["decision"], "REPORT")

    def test_heating(self):
        r = compare(self.data, .5, SUPPORT, .05)
        self.assertLess(r["model1"], r["model2"])
        self.assertAlmostEqual(r["model1"], r["lower"])
        self.assertAlmostEqual(r["model2"], r["upper"])

    def test_new_input(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"alt.csv"
            path.write_text("energy,plus,minus\n0,0.125,0\n1,0.375,0.75\n2,0.375,0\n3,0.125,0.25\n")
            newer = compare(load(path, SUPPORT), 3, SUPPORT, .05)
            old = compare(self.data, 3, SUPPORT, .05)
            self.assertLess(newer["model1"], old["model1"])
            self.assertEqual(newer["decision"], old["decision"])
            self.assertAlmostEqual(newer["upper"], old["upper"])
            path.write_text("energy,plus,minus\n0,1,0\n1,0,1\n")
            with self.assertRaisesRegex(ValueError, "distinguishable"):
                load(path, SUPPORT)

    def test_support_and_invalid_inputs(self):
        wide = compare(load(DEFAULT, (0, 6)), 2, (0, 6), .03)
        self.assertEqual(wide["decision"], "WITHHOLD")
        self.assertEqual(compare(self.data, 2, SUPPORT, .03)["decision"], "REPORT")
        with self.assertRaises(ValueError):
            load(DEFAULT, (0, 2))
        for k in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                compare(self.data, k, SUPPORT, .05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
