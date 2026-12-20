"""Compare exact maxima and signs against independent rational enumeration."""
import unittest
from fractions import Fraction
import numpy as np

from analysis import history_primary as h
from analysis import history_exact as e


class Limits(unittest.TestCase):
    def test_strict_zero(self):
        for s in (1, -1):
            totals = np.zeros((100000, 10), np.int64)
            totals[:, 4] = s * np.repeat([0, 4, -8, 12], [47600, 47600, 2400, 2400])
            values = np.zeros((1488, 10), np.int64)
            values[0, 4] = s * 2
            labels = [str(j) for j in range(10)]
            stats = [dict(numerator=int(x), lower=int(x), upper=int(x)) for x in values.sum(0)]
            reference = h.summarize(labels, values, stats, totals)
            answer = e.correct(reference, totals)
            row = answer['estimates']['4']
            self.assertEqual(row['lo' if s == 1 else 'hi'], 0.0)
            self.assertEqual(row['sign'], 'open')
            self.assertFalse(row['meets'])
            self.assertEqual(answer['exact']['below'], 0)
            self.assertEqual(answer['exact']['equal'], 95200)
            self.assertEqual(answer['exact']['moment']['4'], 860800 * 100000)
            self.assertEqual(answer['estimates']['8']['sign'], 'constant')

    def test_neighboring_values(self):
        for sign in (1, -1):
            r = 10**19
            for t in (-1, 0, 1):
                lo, hi, decision = e.limits(2 * sign, 4, Fraction(r+t, r))
                want = ('positive' if sign == 1 else 'negative') if t < 0 else 'open'
                self.assertEqual(decision, want)
                self.assertEqual((lo == 0 or hi == 0), t == 0)
        self.assertEqual(e.limits(0, 7, Fraction(0, 1)), (0, 0, 'open'))

    def test_compare_order_statistics(self):
        rng = np.random.default_rng(3278)
        for n in (9, 300, 601):
            grid = rng.integers(-24, 25, size=(n, 10))
            grid[:, 3] = 7
            center = rng.integers(-10, 11, 10)
            center[3] = 7
            # Compute exact dispersion from pairwise differences about the sample mean.
            raw = grid.tolist()
            moments = []
            for column in zip(*raw, strict=True):
                mu = Fraction(sum(column), n)
                moments.append(n * sum((x-mu)**2 for x in column))
            vals = sorted(max(Fraction((x-int(y))**2, v)
                              for x, y, v in zip(row, center, moments, strict=True) if v > 0) for row in raw)
            for k in (1, n//2, n):
                m, q, before, same = e.critical_rank(grid, center, k)
                self.assertEqual(m, moments)
                self.assertEqual(q, vals[k-1])
                self.assertEqual(before, vals.index(q))
                self.assertEqual(same, vals.count(q))

    def test_constants(self):
        x = np.zeros((20, 10), np.int64)
        self.assertEqual(e.critical_rank(x, x[0], 19), ([0]*10, None, 0, 0))
