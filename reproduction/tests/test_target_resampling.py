"""Check signed empirical resampling against direct draws and polynomial powers."""
from collections import Counter
from fractions import Fraction
from itertools import product
import unittest

from analysis.target_resampling import analyze, distribution, summary


class EmpiricalSupport(unittest.TestCase):
    def test_ordered_samples(self):
        for table in ((0,), (-2,), (0, 0, 0), (2, 4), (-2, 2, -2), (-3, 0, 4, 4),
                      (-3, 1, 4, 0, -2), (-3, 2, 2, 1, 1)):
            n = len(table)
            all_sums = Counter(map(sum, product(table, repeat=n)))
            frequency = tuple(sorted(Counter(table).items()))
            self.assertEqual(dict(distribution(frequency)), all_sums)
            val = summary([(k, k, k) for k in table])
            y = val["recorded"]
            gaps = sorted(abs(z-sum(table)) for z in all_sums.elements())
            self.assertEqual(y["radius"], gaps[(len(gaps)*19-1)//20])

    def test_invalid_histogram(self):
        for bad in ((), ((0, 0),), ((-2, 1), (-2, 1)), ((1, 1.25),)):
            with self.assertRaises(ValueError):
                distribution(bad)

    def test_duplicate_group(self):
        # Keep the chosen value on every copy of a group. Include ties in neither tail.
        options = [(-1, 1), (0, 2), (-1, 2), (-3, -1)]
        triples = [(a, a, b) for a, b in options]
        s = summary(triples)
        extrema = []
        for change in product(*options):
            scores = list(map(sum, product(change, repeat=len(change))))
            extrema.append((sum(z < 0 for z in scores), sum(z > 0 for z in scores)))
        u, v = zip(*extrema)
        self.assertEqual(s["upper"]["negative"], min(u))
        self.assertEqual(s["lower"]["positive"], min(v))
        self.assertEqual(s["upper"]["positive"], max(v))
        self.assertEqual(s["lower"]["negative"], max(u))

    @classmethod
    def setUpClass(cls):
        cls.result = analyze()

    def test_all_group_polynomials(self):
        # Multiply each distribution independently by repeated convolution.
        for key, panel in self.result["panels"].items():
            n = panel["pairs"]
            self.assertEqual(panel["total"], n**n)
            for name in ("order", "word", "linked"):
                for record in panel.get(name, {}).values():
                    for label, d in record.items():
                        hist = d["hist"]
                        self.assertEqual(sum(c for _, c in hist), n)
                        self.assertEqual(sum(k*c for k, c in hist), d["observed"])
                        low = min(k for k, c in hist)
                        high = max(k for k, c in hist)
                        ways = [1]
                        for _ in range(n):
                            updated = [0]*(len(ways)+high-low)
                            for delta, count in hist:
                                for i, mass in enumerate(ways):
                                    updated[i+delta-low] += count*mass
                            ways = updated
                        actual = [(n*low+i, c) for i, c in enumerate(ways) if c]
                        self.assertEqual(tuple(actual), distribution(tuple(map(tuple, hist))))
                        for flag, sign in (("negative", -1), ("positive", 1)):
                            self.assertEqual(d[flag], sum(c for k, c in actual if sign*k > 0))
                        if label == "recorded":
                            for below, end in (("below", -1), ("through", 0)):
                                self.assertEqual(d[below], sum(c for k, c in actual
                                                              if abs(k-d["observed"]) <= d["radius"]+end))

    def test_published_example(self):
        row = self.result["panels"]["two"]["word"]["repeated.Q"]
        self.assertEqual(row["recorded"]["hist"], [[-1, 11], [0, 208], [1, 7]])
        self.assertEqual((row["recorded"]["observed"], row["recorded"]["radius"]), (-4, 8))
        self.assertTrue(Fraction(5478, 10000) < Fraction(row["upper"]["negative"], 226**226)
                        < Fraction(548, 1000))

    def test_union(self):
        bounds = self.result["simultaneous"]
        for name, num, den in (("joint", 995, 1000), ("extra", 9923, 10000),
                               ("extra_and_joint", 9873, 10000)):
            d = bounds[name]
            self.assertLess(Fraction(num, den), Fraction(d["lower"]))
            self.assertLessEqual(Fraction(d["lower"]), Fraction(d["upper"]))
            self.assertLess(Fraction(d["upper"]), 1)
        self.assertLess(Fraction(bounds["repeated"]["upper"]), Fraction(104, 10000))
        self.assertEqual(Fraction(bounds["extra_and_joint"]["lower"]),
                         Fraction(bounds["joint"]["lower"])+Fraction(bounds["extra"]["lower"])-1)


if __name__ == "__main__":
    unittest.main()
