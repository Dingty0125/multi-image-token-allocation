"""Cross-wording checks with repeated eligibility and adverse marked grades."""
import itertools
import unittest

import numpy as np

from analysis import hint_transfer as t


def scores(v):
    b, m, _, p, c, _, q, o = v
    return [*v, p-c, m-q, m-c, m-q-p+c]


class Endpoints(unittest.TestCase):
    def test_directions(self):
        rng = np.random.default_rng(54)
        for _ in range(25):
            y = rng.integers(2, size=(1, 8))
            flags = rng.integers(2, size=(1, 8)).astype(bool)
            lo, hi = t.limits(y, flags)
            values = [range(2) if mark else [v] for mark, v in zip(flags[0], y[0], strict=True)]
            rows = np.asarray([scores(v) for v in itertools.product(*values)])
            np.testing.assert_array_equal(lo[0], rows.min(axis=0))
            np.testing.assert_array_equal(hi[0], rows.max(axis=0))
            np.testing.assert_array_equal(t.measure(y)[0], scores(y[0]))

    def test_all_calls_marked(self):
        n, a = (np.array([v]) for v in ([0,0,0,0,0,0,0,1], [0,1,0,0,1,0,0,1]))
        marks = np.ones_like(n, dtype=bool)
        out = t.selected_bounds(n, a, marks, marks, np.array([1]), True)
        self.assertEqual(out["size"], [1,0,1])
        self.assertEqual(out["preview_misses"], [1,0,1])
        self.assertEqual(out["outcomes"]["net"], [1,-1,1])
        self.assertEqual(out["outcomes"]["shift"], [2,-2,2])
        n[0, 0] = 1
        fixed = t.selected_bounds(n, a, marks, marks, np.array([1]), False)
        self.assertEqual(fixed["outcomes"]["QQ"], [0,0,0])
        free = t.selected_bounds(n, a, marks, marks, np.array([1]), True)
        self.assertEqual(free["outcomes"]["QQ"], [0,-1,1])


class Wordings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.primary, cls.reordered = t.analyze().values()

    def test_two_layouts(self):
        self.assertEqual(self.primary, self.reordered)
        table = self.primary["frozen"]
        self.assertEqual([table[w]["size"] for w in "UNA"], [78, 84, 60])
        for s, row in table.items():
            for k in t.NAMES:
                self.assertEqual(row["changes"][s][k], [0,0,0])
        self.assertEqual(table["N"]["miss"], 0)
        for text, m, c in (("N", 57, 34), ("A", 65, 51)):
            self.assertEqual(table["N"]["answers"][text]["001"][0], m)
            self.assertEqual(table["N"]["answers"][text]["110"][0], c)

    def test_overlap(self):
        self.assertEqual(self.primary["MQ_against_named_B"], {"A":[19,0,27,38], "N":[22,5,24,33]})
        cube = self.primary["N_MQ_CQ_A_B"]
        self.assertEqual(cube["all"], [15,0,7,5,13,22,11,11])
        self.assertEqual([a+b for a,b in zip(cube["retained"], cube["departures"], strict=True)],
                         cube["all"])
        self.assertEqual(self.primary["partitions"]["named_B_pass"]["answers"]["N"]["QQ"][0], 17)

    def test_eligibility_and_pairs(self):
        free = self.primary["named"]["reselect"]
        self.assertEqual(free["size"], [84,76,100])
        self.assertEqual(free["outcomes"]["net"], [27,19,32])
        self.assertEqual(free["outcomes"]["lost"], [0,0,3])
        for k, r in (("PP",13),("QQ",12),("QP",10),("shift",12),("A_MQ_vs_A_B",11),("N_MQ_vs_A_B",11)):
            ref = self.primary["empirical"][k]["recorded"]
            self.assertEqual(ref["radius"], r)
            self.assertTrue(20*ref["below"] < 19*174**174 <= 20*ref["through"])


if __name__ == "__main__":
    unittest.main()
