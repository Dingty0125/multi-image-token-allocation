"""Check the finite resampling law, the grade bounds and the original prompts."""
from collections import Counter
from fractions import Fraction
from itertools import product
import unittest

from analysis import photo_pool as p


class SmallExamples(unittest.TestCase):
    def test_counting(self):
        for strata in [([3],), ([-1,1],[0,0]), ([0,0,-1],[-2,2],[1,1]),
                       ([-2,0,2],[-4,0,0,2],[0]), ([-2,1,1],[1],[2,2],[-1,2])]:
            hist = [Counter(t) for t in strata]
            choices = [x for s in strata for x in [s]*len(s)]
            actual = Counter(map(sum, product(*choices)))
            self.assertEqual(p.law(hist), actual)
            report = p.empirical(hist)
            s = sum(sum(x) for x in strata)
            self.assertEqual(report["observed"], s)
            n = sum(actual.values())
            self.assertEqual(report["total"], n)
            self.assertEqual(Fraction(report["variance"]),
                             Fraction(sum(v*(k-s)**2 for k,v in actual.items()), n))
            self.assertLess(20*report["below"], 19*n)
            self.assertGreaterEqual(20*report["through"], 19*n)

    def test_signs_on_same_draw(self):
        raw = {"a":{"all":[[1,0,1],[2,2,2]], "gain":[[-1,-1,-1],[0,-1,0]]},
               "b":{"all":[[-1,-2,-1],[1,1,1]], "gain":[[-1,-1,0],[0,0,1]]}}
        summary = p.summarize(raw, {"a":1,"b":2})
        for name, i, j in (("observed",0,0), ("forced",1,2)):
            hits = 0
            for a,b,c,d in product(range(2), repeat=4):
                def value(t, index):
                    return sum(w*raw[key][t][x][index] for key,x,w in
                               [("a",a,1),("a",b,1),("b",c,2),("b",d,2)])
                hits += value("all", i)>0 and value("gain", j)<0
            r = summary["opposite"][name]
            self.assertEqual(r["total"], 16)
            self.assertTrue(r["lower"]<=hits<=r["upper"])

    def test_joint_regrading(self):
        for opts in product([(0,), (1,), (0,1)], repeat=4):
            outcomes = [p.changes(*a) for a in product(*opts)]
            for name in ("S","K"):
                self.assertTrue(all(a[name] == a[name+" adds"]-a[name+" misses"]-
                                    a[name+" loses other"] for a in outcomes))
                for d in (-1,1):
                    n = max(d*a[name] for a in outcomes)
                    g = min(d*a[name+" misses"] for a in outcomes)
                    self.assertIn((n,g),[(d*a[name],d*a[name+" misses"]) for a in outcomes])
                    self.assertEqual(max(d*a[name+" triple"] for a in outcomes), n-2*g)


class Recorded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = p.analyze()

    def test_panels(self):
        r = self.result["panels"]
        self.assertEqual([v["requests"] for v in r.values()],[1088,628,1808,696])
        self.assertEqual([v["misses"] for v in r.values()],[58,42,50,16])
        self.assertEqual([v["missed_gains"] for v in r.values()],[3,0,0,1])
        for v in r.values():
            self.assertGreater(v["all"]["recorded"]["observed"], 0)
            self.assertLess(v["gain"]["recorded"]["observed"], 0)

    def test_two_weightings(self):
        x = self.result["joint"]
        self.assertEqual(x["requests"]["cells"],{"all":[948,416,194,2662],"gain":[48,65,113,296]})
        for k, expected in (("requests",[(222,139,290,59),(-48,-81,-8,33)]),
                            ("pairs",[(293,177,383,79),(-66,-112,-11,43)])):
            for t, values in zip(("all","gain"),expected,strict=True):
                r = x[k][t]
                self.assertEqual(tuple(r[m]["observed"] for m in p.KINDS)+(r["recorded"]["radius"],),
                                 values)
            for drop in x[k]["exclusions"].values():
                self.assertTrue(drop["gain"]<0<drop["all"])
            obs, worst = (x[k]["opposite"][q] for q in ("observed","forced"))
            self.assertGreater(1000*obs["lower"],998*obs["total"])
            self.assertLess(10*worst["upper"],7*worst["total"])
            self.assertGreater(100*worst["lower"],66*worst["total"])

    def test_policy(self):
        d = self.result["replacement"]["requests"]
        self.assertEqual([b-c for a,b,c,e in d["by_anchor"]],[211,-48,48,11])
        self.assertEqual(d["crossing"],{"S":["302/161","262/193","89/36"]})
        t = d["changes"]
        self.assertEqual([t[k][0] for k in ("S adds","S misses","S loses other")],[347,161,45])
        self.assertEqual(t["S"],[141,69,212])
        self.assertEqual(t["K"],[-81,-146,-2])
        self.assertEqual(t["S triple"],[-181,-317,-76])


if __name__ == "__main__":
    unittest.main()
