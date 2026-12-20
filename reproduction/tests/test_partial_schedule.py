"""Exact partial-row bounds, small discrete cases and input checks."""
import itertools
from fractions import Fraction as F
import unittest

from partial_schedule import bracket, evaluate, residual, score, visible


class TestPartialSchedule(unittest.TestCase):
    def test_attainment(self):
        # All relative deviations in {-rho, 0, rho}, preserving the total.
        rho = F(1, 5)
        for k in range(1, 9):
            prefixes = [set() for _ in range(k)]
            for v in itertools.product((-1, 0, 1), repeat=k):
                if sum(v):
                    continue
                for j in range(1, k + 1):
                    prefixes[j-1].add(j + rho * sum(v[:j]))
            for j, values in enumerate(prefixes, 1):
                self.assertEqual(visible(k, k * 2, j, rho), 2 * min(values))
                if k > 1:
                    self.assertEqual(visible(k, 1, j, rho), max(values) / k)
                self.assertEqual(visible(k, k, j, rho), j)
                self.assertEqual(visible(k, k * 2, j, rho, protect=j), 2 * j)

    def test_classification(self):
        for p, c, m in ((0, 26976, 30238), (1, 28049, 33520)):
            for name, base in (("C", c), ("M", m)):
                self.assertEqual(bracket(name, p), [base, base + 1])
                for i in (0, 1):
                    v = residual(name, F(base + i, 10**6), p)
                    self.assertEqual(v > 0, (name == "C") != bool(i))
                    self.assertNotEqual(v, 0)
            for pct, bits in ((0, "0011"), (3, "0001"), (4, "0101")):
                item = evaluate(F(pct, 100), p)
                self.assertEqual(item["P"], bits)
                self.assertEqual(item["Q"], "0101")

    def test_invalid(self):
        for values in ((0, 1, 0), (1, -2, 0), (1, 1, -1),
                       (1, 1, 1), (1, 1, 0.3), (2, 3, 0, -1)):
            with self.assertRaises(ValueError):
                score(*values)
        for bad in (0, 4):
            with self.assertRaises(ValueError):
                visible(3, 4, bad, F(1, 2))
        with self.assertRaises(ValueError):
            bracket("O")


if __name__ == "__main__":
    unittest.main()
