"""Regression tests for the retrospective change of protected reader."""
from itertools import product
from pathlib import Path
import unittest

from analysis import reference_choice as study


class ProtectedTests(unittest.TestCase):
    def test_same_inputs(self):
        for b, o, x, k, r in product((0,1), repeat=5):
            with self.subTest(grades=(b,o,x,k,r)):
                before, after, change = study.terms(b,o,x,k,r)
                self.assertEqual(before, k-r if b < o else 0)
                self.assertEqual(after, k-r if b < x else 0)
                self.assertEqual(change, after-before)
                self.assertEqual(study.terms(b,x,o,k,r), (after,before,-change))
                self.assertEqual(study.terms(b,o,x,r,k), (-before,-after,-change))

    def test_released_execution(self):
        root = Path(__file__).resolve().parents[1]/"data"
        output = study.compare(study.rows(study.read(root)))
        self.assertEqual(output["cells"], {"both":[357,287,345], "O_only":[34,8,8],
                                           "X_only":[319,291,223], "neither":[503,25,7]})
        self.assertEqual(output["crossover"], "34/3")
        for name, (point, radius, bounds) in {
                "O":(-58,29,[-76,-42]), "X":(10,42,[-15,34]),
                "change":(68,29,[44,95])}.items():
            test = output["tests"][name]
            self.assertEqual([point, radius, bounds],
                             [test["delta"], test["radius"], test["regrade"]])
            self.assertEqual([point-radius,point+radius],test["band"])
            self.assertEqual([sum(n for x,n in h) for h in test["histograms"]],[157,226,174])
            self.assertEqual(sum(x*n for h in test["histograms"] for x,n in h), point)
        self.assertEqual(output["lines"]["111"],[2186,391])
        self.assertEqual(output["lines"]["Hard"],[2496,361])


if __name__ == "__main__":
    unittest.main()
