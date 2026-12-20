"""Prespecified menu, alias, ranking and weighting checks on small exact cases."""
from fractions import Fraction as F
from itertools import product
import unittest

import numpy as np

from analysis import page_suffix as menu


class SuffixTest(unittest.TestCase):
    def test_readout_order(self):
        coords = (("H", 336, 384, 96, 192, 288, 360, 372),
                  ("H", 336, 384, 96, 0, 12, 24, 48))
        indices = ((16, 8, 5, 6, 7, 13, 14, 15), (10, 0, 3, 1, 2, 4, 11, 12))
        matrices = []
        for arm in coords:
            z = np.zeros((2, 18), dtype=int)
            for s, order in enumerate(indices):
                for label, cell in zip(arm, order, strict=True):
                    z[:, cell] = (-1 if label == "H" else label) + 1000 * s
            z[:, [9, 17]] = z[:, [0, 8]]
            matrices.append({k:z.copy() for k in menu.hp.MARKS})
        aligned = menu.join(*matrices, [0, 1])
        for a in aligned.values():
            for i in (0, 1):
                self.assertEqual((a[i] - i*1000).tolist(), [-1, *menu.QUOTAS])
        # Even an unused orientation's second copy must match.
        matrices[1]["first"][1, 17] += 1
        with self.assertRaises(AssertionError):
            menu.join(*matrices, [0, 1])

    def test_all_small_completions(self):
        # Independent quarter lattice contains every possible knot for these records.
        lattice = [F(i, 4) for i in range(5)]
        for y in product(lattice[::2], repeat=4):
            for flags in product((False, True), repeat=4):
                rows = menu.record(y, flags, 2)
                limits = [[] for _ in rows]
                options = [lattice if f else (v,) for v, f in zip(y, flags, strict=True)]
                for h, a, o, b in product(*options):
                    g = max(h-o, 0)
                    for store, x in zip(limits, (a, o, b, max(a, o, b)), strict=True):
                        # Compute intersection length by counting covered quarter bins.
                        j = sum(o < p <= h and x >= p for p in lattice) * F(1, 4)
                        store.append(2*j-g)
                for col, r in zip(limits, rows, strict=True):
                    self.assertEqual((min(col), max(col)), r[-2:])
                self.assertLessEqual(rows[1][-1], 0)

    def test_aggregation(self):
        # Two different choices win different requests. Tied fixed optima
        # can both lose to the envelope. O itself cannot contribute.
        a = [1] + [0] * 11
        b = a.copy()
        a[1], b[2] = 1, 1
        marked = [False] * 12
        obs = [menu.record(v, marked) for v in (a, b)]
        tags = [(0, 0, 0, 0, 1, 1), (1, 1, 0, 1, 0, 1)]
        result = menu.summarize(obs, tags, "exact", [1, 1])
        self.assertEqual(result["best"], ["0", "12"])
        for k in result["best"]:
            self.assertEqual(result["rows"][k]["share"], "1/2")
            self.assertEqual(result["rows"][k]["C"], "0")
        self.assertEqual(result["rows"]["Any"]["share"], "1")
        zero = menu.record([0] * 12, marked)
        rows = menu.summarize([zero, zero], tags, "exact", [1, 1])["rows"]
        self.assertTrue(all("share" not in r for r in rows.values()))

    def test_assigned_weights(self):
        tags = [(int(i >= 100), 0, i, i, 0, int(i >= 708)) for i in range(834)]
        unique = [i >= 6 for i in range(834)]
        for name, want in (("all", F(50)), ("agreement", F(100*734, 734+608)),
                           ("unique", F(50)), ("exact", F(10000, 834))):
            ids, w = menu.exposures(tags, name, unique)
            self.assertEqual(sum(w), 100)
            self.assertEqual(sum(x for i, x in zip(ids, w, strict=True) if i < 100), want)
        self.assertEqual(menu.ORDER, -(-239*(menu.DRAWS + 1)//240))

    def test_both_uncertain_candidates(self):
        row = menu.record((1, 0, F(1, 2), 1), (0, 1, 0, 1), 1)
        self.assertEqual(row[0][-2:], (-1, 0))
        self.assertEqual(row[-1][-2:], (-F(1, 2), 1))


if __name__ == "__main__":
    unittest.main()
