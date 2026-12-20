"""Shared grades, matching products and sharp breakpoints."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from analysis.target_crossing import (ROOT, candidate_sets, differences, pairing,
                                      summarize)
from analysis.target_pairs import cross_metrics


def enumerate_totals(sets):
    states = {(0, 0)}
    for allowed in sets:
        states = {(a+c, b+d) for a, b in states for c, d in allowed}
    return states


class TestCrossing(TestCase):
    def test_factorization(self):
        for v in product((0, 1), repeat=4):
            a, b, c, d = v
            self.assertEqual(pairing(v), a*c+b*d-a*b-c*d)
            if pairing(v):
                self.assertEqual(sum(v), 2)
                self.assertNotEqual(a, d)
                self.assertNotEqual(b, c)

    def test_eligibility(self):
        for raw in product((0, 1), repeat=12):
            # O is one, since a zero can be absorbed into each control.
            b, m, c = raw[:4], raw[4:8], raw[8:]
            rows = tuple((x, 1, 0, 0, y, z) for x, y, z in zip(b, m, c))
            r = cross_metrics(rows)
            self.assertEqual(differences(rows), (r["repeated.Q"], r["joint.Q"]))

    def test_coupled_roots(self):
        for tag, mode in product(("familiar", "two"), ("own", "display", "photo")):
            idx, original, freed, _ = candidate_sets(tag, mode, "primary", ROOT)
            for options in (original, freed):
                actual = summarize(idx, options)
                pts = enumerate_totals(options)
                for j, key in enumerate(("repeated", "joint")):
                    vals = [x[j] for x in pts]
                    self.assertEqual(actual["bounds"][key], [min(vals), max(vals)])
                if tag == "two":
                    self.assertTrue(all(a > 0 > b for a, b in pts))
                    roots = [F(a, a-b) for a, b in pts]
                    self.assertEqual([F(r["root"]) for r in actual["roots"]], [min(roots), max(roots)])
                    for root in actual["roots"]:
                        self.assertIn(tuple(root["endpoints"]), pts)
                        self.assertEqual(sum(row["count"] for row in root["witness"]), len(idx))
                        self.assertTrue(all(z["take"] in z["choices"] for z in root["witness"]))
                else:
                    self.assertIsNone(actual["roots"])

    def test_increasing(self):
        options = [((-2, 1), (-1, 2)), ((0, 0),)]
        out = summarize([0, 1], options)
        self.assertEqual(out["orientation"], -1)
        self.assertEqual([e["root"] for e in out["roots"]], ["1/3", "2/3"])
