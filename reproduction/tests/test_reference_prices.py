"""Check the decision threshold, shared grades and exact failure calculations."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import unittest

from analysis.reference_prices import (B, H, LABELS, O, X, analyze, extreme, law,
                                        line, lower_bound, threshold)


class PriceTests(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(threshold([(0,0),(-3,0)]),1)
        self.assertIsNone(threshold([(1,0),(9,3)]))
        self.assertEqual(threshold([(3,2),(8,7),(0,0)]),F(5,2))
        self.assertEqual(threshold([(2,3),(4,6)]),F(5,3))
        with self.assertRaises(AssertionError):
            threshold([(0,-2)])

    def test_common_flags(self):
        for y in product((0,1),repeat=4):
            for flags in product((0,1),repeat=4):
                options=[(0,1) if f else (v,) for f,v in zip(flags,y,strict=True)]
                completions=list(product(*options))
                for ref in (1,3):
                    lo,hi=[extreme(y,flags,ref,s) for s in (-1,1)]
                    for j in range(4):
                        def score(z,w):
                            d,l=line(z,ref,j)
                            return d-(w-1)*l
                        for w in (1,F(10,7),4,5,13):
                            vals=[(v[j]-v[ref])*(w if v[ref] and not v[B] else 1)
                                  for v in completions]
                            self.assertEqual((min(vals),max(vals)),(score(lo,w),score(hi,w)))

    def test_atoms_and_ties(self):
        hist=[Counter((-1,0)),Counter((0,0,2)),Counter((1,))]
        dist=law(hist)
        brute=Counter(sum(row) for row in product((-1,0),(-1,0),(0,0,2),(0,0,2),(0,0,2),(1,)))
        self.assertEqual(dist,dict(brute))
        self.assertGreater(dist[0],0)
        self.assertEqual(lower_bound([5,7],10),0)
        self.assertEqual(lower_bound([1,2],10),F(7,10))

    def test_replay(self):
        r=analyze()
        self.assertEqual((LABELS[H],LABELS[O],LABELS[X]),("Hard","O","X"))
        self.assertEqual((r["pairs"],r["records"]),(557,3132))
        p=r["prices"]
        for ref,values in (("O",["304/53","34/3","387/22"]),("X",["1","10/7","107/30"])):
            self.assertEqual([p[ref][k]["threshold"] for k in ("lower","recorded","upper")],values)
        self.assertGreater(F(r["lower"]),F(99998,100000))
        self.assertEqual(r["tests"]["Hard-O"]["worst"],39)
        self.assertEqual(min(v["worst"] for k,v in r["tests"].items() if k.startswith("X-")),13)


if __name__=="__main__":
    unittest.main()
