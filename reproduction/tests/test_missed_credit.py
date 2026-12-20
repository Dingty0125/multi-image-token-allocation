"""Invented inputs for the fixed-panel missed-credit certificates."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
import unittest

from analysis import missed_credit as a
from analysis import verify_credit as b

ZERO, HALF, ONE = F(0), F(1, 2), F(1)


class Sensitivity(unittest.TestCase):
    def test_projection_vs_order_and_grid(self):
        # Enumerate *all* admissible quarter grades for each of the three scores.
        grid = tuple(F(j, 4) for j in range(5))
        pieces = tuple(combinations_with_replacement(grid, 2))
        for intervals in product(pieces, repeat=3):
            v = sum(intervals, ())
            pools = [tuple(x for x in grid if lo <= x <= hi) for lo, hi in intervals]
            observed = [a.credit(*trial) for trial in product(*pools)]
            for t in (ZERO, F(1, 3), HALF, ONE):
                costs = [l-t*g for g, l in observed]
                for high, pick in enumerate((min, max)):
                    g, l, _ = a.optimize(Counter({v: ONE}), t, bool(high))
                    self.assertEqual(g >= l >= ZERO, True)
                    self.assertEqual(l-t*g, pick(costs))
                    self.assertEqual(b.extrema(intervals, t, bool(high)), pick(costs))

    def test_ratio_crossing(self):
        # A strict deficit of one is fixed on the first input. On the next,
        # gross gain spans [0,1] and only the part above 1/2 is missed.
        fixed = (ONE, ONE, ZERO, ZERO, ZERO, ZERO)
        free = (ZERO, ONE, ZERO, ZERO, HALF, HALF)
        cover = (HALF, HALF, ZERO, ZERO, ONE, ONE)
        weights = [ONE, F(2), ONE]
        row = a.summarize([fixed, free, cover], weights)
        self.assertEqual(F(row["L_min"]), F(1, 4))
        self.assertEqual(F(row["G_min"]), F(3, 8))
        self.assertEqual([F(u["t"]) for u in row["share"]], [F(2, 5), F(2, 3)])
        self.assertEqual(row["forced"], 1)
        self.assertEqual(row["full"], 1)
        data = [(ONE, ((ONE, ONE), (ZERO, ZERO), (ZERO, ZERO)), ONE, False),
                (F(2), ((ZERO, ONE), (ZERO, ZERO), (HALF, HALF)), HALF, True),
                (ONE, ((HALF, HALF), (ZERO, ZERO), (ONE, ONE)), -HALF, False)]
        b.validate(data, row)
        for key in ("G", "L", "t", "witness"):
            broken = deepcopy(row)
            broken["share"][0][key] = "0" if key != "witness" else "000"
            with self.assertRaises((AssertionError, ValueError)):
                b.validate(data, broken)

    def test_zero_gain_and_real_endpoints(self):
        other = (ZERO, ONE, ZERO, ONE, ZERO, ONE)
        row = a.summarize([other], [ONE])
        self.assertIsNone(row["share"])
        b.validate([(ONE, ((ZERO, ONE),)*3, ZERO, True)], row)
        for best in (ZERO, HALF, ONE):
            v = (ONE, ONE, ZERO, ZERO, best, best)
            row = a.summarize([v], [ONE])
            self.assertEqual([F(r["t"]) for r in row["share"]], [ONE-best]*2)
            b.validate([(ONE, ((ONE, ONE), (ZERO, ZERO), (best, best)),
                         ONE-best, False)], row)
        with self.assertRaises(ValueError):
            a.summarize([], [])
        with self.assertRaises(ValueError):
            a.summarize([other], [ZERO])

    def test_covered_is_not_difference_of_minima(self):
        # One free baseline can set G and L to zero together. The two
        # minima alone do not specify the range of covered gain.
        only = (ONE, ONE, ZERO, ONE, HALF, HALF)
        fixed = (ONE, ONE, ZERO, ZERO, ZERO, ZERO)
        cases = [(ONE, ((ONE, ONE), (ZERO, ONE), (HALF, HALF)), ZERO, True),
                 (ONE, ((ONE, ONE), (ZERO, ZERO), (ZERO, ZERO)), ONE, False)]
        r = a.summarize([only, fixed], [ONE, ONE])
        self.assertEqual(tuple(map(F, r["covered"])), (ZERO, F(1, 4)))
        b.validate(cases, r)
        # With a flagged reuse winner only, the gain is always one and
        # missed credit can fall to zero, so subtracting minima gives the
        # maximum covered credit. The lower endpoint is zero.
        flexible = (ONE, ONE, ZERO, ZERO, ZERO, ONE)
        result = a.summarize([flexible], [ONE])
        self.assertEqual(F(result["G_min"])-F(result["L_min"]), ONE)
        self.assertEqual(tuple(map(F, result["covered"])), (ZERO, ONE))
        b.validate([(ONE, ((ONE, ONE), (ZERO, ZERO), (ZERO, ONE)), ONE, True)], result)
        # Add one input with free fetch credit and fixed perfect reuse.
        # The difference of minima lies strictly inside this range.
        open_fetch = (ZERO, ONE, ZERO, ZERO, ONE, ONE)
        mid = a.summarize([flexible, open_fetch], [ONE, ONE])
        self.assertEqual(F(mid["G_min"]) - F(mid["L_min"]), HALF)
        self.assertEqual(tuple(map(F, mid["covered"])), (ZERO, ONE))
        altered = deepcopy(result)
        altered["covered"] = ["1", "1"]
        with self.assertRaises(AssertionError):
            b.validate([(ONE, ((ONE, ONE), (ZERO, ZERO), (ZERO, ONE)), ONE, True)], altered)

    def test_joint_mean_and_missed(self):
        # One input always loses all credit. Two always have surplus credit.
        v = (ONE, ONE, ZERO, ZERO, ZERO, ZERO)
        u = (ZERO, ZERO, ZERO, ZERO, ONE, ONE)
        x = a.summarize([v, u], [ONE, F(2)])
        y = a.summarize([v, u], [F(2), ONE])
        self.assertTrue(x["joint"])
        self.assertFalse(y["joint"])
        self.assertEqual((x["forced"], y["forced"]), (1, 1))
        self.assertEqual([r["t"] for r in x["share"]], ["1", "1"])

    def test_two_references(self):
        def fake(s):
            return [s, s, 1, 0, 0, 0, 0, 0]
        labels = [fake(0.5), fake(1)]
        self.assertEqual(b.grades(labels, "ANLS"), F(3, 4))
        self.assertEqual(b.grades(labels, "exact"), HALF)
        self.assertEqual(b.grades([[0, 1, 2, 0, 0, 0, 1, 0]], "literal"), ONE)
        labels[1][5] = 1
        with self.assertRaises(AssertionError):
            b.grades(labels, "ANLS")
        with self.assertRaises(AssertionError):
            b.grades([[1, 1, 31, 1, 0, 0, 0, 0]], "exact")

    def test_irrelevant_flags(self):
        # V8 and Hard16 may be flagged. Only V14 and U/X belong to the contrast.
        q = {k: ZERO for k in b.ARMS}
        q["V14"] = ONE
        replies = {k: [[0, 0, 32, int(k in ("V8", "Hard16")), 0, 0, 0, 0]]
                   for k in b.ARMS}
        for name, first, later in [(None, 1, 1), ("X2", 1, 0), ("V14", 0, 0)]:
            if name:
                replies[name][0][5] = 1
                replies[name][0][4] = int(name == "V14")
            out = []
            for i, tag in zip((4, 5), b.FLAGS[1:], strict=True):
                flags = [d[0][i] or d[0][3] for d in replies.values()]
                v = a.box(list(q.values()), flags)
                row = a.summarize([v], [ONE])
                projected = b.project_row(ONE, q, replies, tag)
                b.validate([projected], row)
                out.append(row["forced"])
            self.assertEqual(out, [first, later])


if __name__ == "__main__":
    unittest.main()
