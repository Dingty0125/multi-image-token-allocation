"""Additional independent checks on predetermined artificial results."""
import itertools
import unittest
from fractions import Fraction as F

try:
    import numpy as np
    from analysis import recheck_fetch as audit
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    np = None


@unittest.skipIf(np is None, 'NumPy is required')
class Audit(unittest.TestCase):
    def test_ternary(self):
        """Enumerate all weak orders and all flag patterns for b, o and the other maximum."""
        values = [F(0), F(1, 3), F(2, 3), F(1)]
        for center in itertools.product(values, repeat=3):
            for bits in itertools.product((False, True), repeat=3):
                a, flags = [F()] * 21, [False] * 21
                for j, v, b in zip((4, 19, 0), center, bits, strict=True):
                    a[j], flags[j] = v, b
                lo, hi = audit.box(a, flags)
                choices = [values if x else [t] for t, x in zip(center, bits, strict=True)]
                results = [2*max(0, o-max(b, r))-max(0, o-b) for b, o, r in itertools.product(*choices)]
                self.assertEqual((lo[5], hi[5]), (min(results), max(results)))

    def test_signed_limbs(self):
        """Use awkward scales, mixed signs and tiny residuals."""
        f = F(1, (1 << 70) + 3)
        rows = [(0, (f, -f, F(1, 7), 0, 1, -1), F(1, 11)),
                (1, (1, 1, F(1, 3), 0, 0, f), F(1, 9)),
                (2, (0, -1, -1, 0, F(2, 3), 1), F(1, 7))]
        r = np.random.default_rng(44)
        pop = [0, 1, 2]
        mean, cols, scales = audit.centered(pop, rows, sum(v for _, _, v in rows), 3)
        draw = audit.samples(r, cols, scales, 50)
        self.assertTrue(any(max(map(abs, c)).bit_length() > 64 for c in cols))
        for expected, indices in zip(draw, np.random.default_rng(44).integers(3, size=(50, 3)), strict=True):
            s = [rows[i] for i in indices]
            mass = sum(w for _, _, w in s)
            exact = [float(sum(w*y[k] for _, y, w in s)/mass-m) for k, m in enumerate(mean)]
            np.testing.assert_array_equal(expected, exact)

    def test_reject_zero(self):
        r = np.random.default_rng(44)
        with self.assertRaises(AssertionError):
            audit.samples(r, [[0, 0]]*6 + [[1, 0]], [F(1)]*7, 50)


if __name__ == '__main__':
    unittest.main()
