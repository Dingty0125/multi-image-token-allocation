"""Exhaustive binary examples for the packaged two-panel summary."""
from fractions import Fraction
from itertools import product
import unittest
from paired_readout import anchor_change, integers, summary


class ReadoutTests(unittest.TestCase):
    def test_individual(self):
        for y in product(range(2),repeat=8):
            r=summary([("a","0",288,100,y)],1)
            saved=bool(y[7] and not y[0])
            self.assertEqual(r["gain"],int(saved))
            self.assertEqual(r["loss"],int(y[0] and not y[7]))
            self.assertEqual(r["saved"],list(y) if saved else [0]*8)
            self.assertEqual((r["PP"],r["QQ"],r["QP"],r["PQ"]),
                             tuple(a-b for a,b in ((y[3],y[4]),(y[1],y[6]),
                                                     (y[1],y[4]),(y[3],y[6]))) if saved else (0,)*4)
            self.assertEqual(r["D"],r["QQ"]-r["PP"])
            a=anchor_change([y])
            self.assertEqual(a["net"],y[5]-y[7])
            self.assertEqual(a["dropped"],int(saved and not y[5]))
            self.assertEqual(a["entered"],int(not y[0] and y[5] and not y[7]))
            self.assertEqual(a["prefix_alone_fails"],int(saved and not y[5] and not y[2]))
            self.assertEqual(a["QP_old"],r["QP"])
            self.assertEqual(a["QP_new"],y[1]-y[4] if not y[0] and y[5] else 0)

    def test_denominators(self):
        rows=[(g,key,288,25,(0,1,1,0,0,1,0,1)) for g in "ab" for key in "01"]
        self.assertEqual(summary(rows,2)["QQ"],4)
        self.assertEqual(integers({"b":{"c":Fraction(4,2)}}),{"b":{"c":2}})
        with self.assertRaises(ValueError):integers(Fraction(1,3))
        with self.assertRaises(AssertionError):summary(rows[:-1],2)


if __name__=="__main__":
    unittest.main()
