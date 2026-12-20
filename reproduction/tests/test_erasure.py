"""Check the original-gain replay, physical-row regrading and opposite-target test."""
import copy
from itertools import product
import unittest

from analysis import erasure as e


class SharedCalls(unittest.TestCase):
    def test_opposite_items_share_a_row(self):
        rows = [dict(iteration=j, slot=j % 2) for j in range(4)]
        flags = dict(tie=[[0]*9 for _ in range(2)], cap=[[1]*9 for _ in range(2)])
        grades = [[[0]*9 for _ in range(2)] for _ in range(2)]
        b = set(e.alternatives(rows, flags, grades, "B"))
        self.assertEqual(b, {(0,)*4, (1, 0, 0, 1), (0, 1, 1, 0)})
        mq = set(e.alternatives(rows, flags, grades, "MQ"))
        self.assertEqual(len(mq), 9)
        self.assertEqual(mq, {v for v in product(range(2), repeat=4)
                              if v[0]+v[2] <= 1 and v[1]+v[3] <= 1})
        for row in rows:
            row["slot"] = 0
        self.assertEqual(set(e.alternatives(rows, flags, grades, "CQ")), b)

    def test_bounds_with_shared_direction(self):
        x = dict(MP=[1, 1, 4], MQ=[2, 0, 2], CP=[2, 1, 3], CQ=[3, 0, 4])
        self.assertEqual(e.nets(x)["shift"], [0, -7, 4])
        self.assertEqual(e.nets(x)["QP"], [0, -3, 1])

    def test_invalid_extra(self):
        key = "mheval7"
        root = e.history.DATA
        extra = e.history.read(root/"erasure.json.gz")[key]["displays"][0]
        rows = e.history.read(root/"grids"/(key+".json.gz"))["examples"][:4]
        e.verify(rows, extra)
        for k in ("whole", "cap", "tie"):
            other = copy.deepcopy(extra)
            other[k][0][4] ^= 1
            with self.assertRaises(AssertionError):
                e.verify(rows, other)
        other = copy.deepcopy(extra)
        other["whole"][0][7] = other["whole"][1][7] = 1
        with self.assertRaises(AssertionError):
            e.verify(rows, other)


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores = e.analyze()

    def test_frozen(self):
        p = self.scores["mheval7"]
        self.assertEqual((p["gains"], p["tied"]), (134, 2))
        for label, values in (("original", (0, 45, 100, 107, 55, 134)),
                              ("bare", (26, 39, 84, 84, 42, 89))):
            self.assertEqual(tuple(p["levels"]["gains"][label][a][0] for a in e.ARMS), values)
        self.assertEqual(p["links"]["swap"], dict(original=16, bare=12, both=8, neither=98))
        self.assertEqual(p["contrasts"]["gains"]["bare"]["QQ"], [42, 41, 43])

    def test_paired(self):
        p = self.scores["mheval7"]["opposite"]["MQ"]
        self.assertEqual(p["both"], [253, 251, 259])
        self.assertEqual(p["excess"], [196, 193, 205])
        self.assertEqual((p["neither"], p["orders"], p["pairs"], p["same_cue_both_orders"]),
                         (57, 131, 86, 45))
        for key, panel in self.scores.items():
            self.assertGreater(panel["opposite"]["MQ"]["excess"][1], 0)
            for arm, row in panel["opposite"].items():
                self.assertEqual(row["both"][0] + row["one"] + row["neither"], panel["cue_orders"])
                self.assertEqual(row["both"][0] - row["neither"], row["excess"][0])
                self.assertLessEqual(row["same_cue_both_orders"]*2, row["orders"])
                for text in ("original", "bare"):
                    shared = panel["links"][arm]
                    self.assertEqual(shared["both"] + shared[text],
                                     panel["levels"]["gains"][text][arm][0])


if __name__ == "__main__":
    unittest.main()
