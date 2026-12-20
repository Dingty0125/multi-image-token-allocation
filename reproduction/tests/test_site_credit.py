"""Site credit algebra and uncertainty. No measurement or model access."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from unittest import TestCase

import numpy as np
from analysis import site_credit as sc


class CreditTest(TestCase):
    def test_all_binary_outcomes(self):
        for o,z,h in product(range(2),repeat=3):
            v=sc.components(o,z,h)
            self.assertEqual(v[3:9],(int(h>o),int(o==0 and h==z==1),int(z>max(o,h)),
                                      int(o>h),int(o>z),int(h>z)))
            self.assertEqual(v[9:],(h-o,(z-o)-(h-z),(2*z-1)*(1-o)*h))

    def test_thresholds(self):
        grid=[F(i,5) for i in range(6)]
        for triple in product(grid,repeat=3):
            integral=[sum(col,F())/5 for col in zip(*(sc.components(*(int(v>=t) for v in triple))
                       for t in grid[1:]),strict=True)]
            self.assertEqual(sc.components(*triple),tuple(integral))

    def test_photo_integer_after_fractional_scores(self):
        # The photo histogram needs integer types, even for a tuple used on a page.
        for flags in product((0,1),repeat=3):
            for grades in product((0,1),repeat=3):
                page=sc.record(tuple(map(F,grades)),flags)
                photo=sc.record(grades,flags)
                self.assertEqual(page,photo)
                self.assertTrue(all(type(x) is int for x in photo))
                self.assertTrue(all(type(x) is F for x in sc.record(tuple(map(F,grades)),flags)[:3]))

    def test_shared_labels(self):
        levels=[F(i,4) for i in range(5)]
        for row in product(levels,repeat=3):
            for flags in product((0,1),repeat=3):
                r=sc.record(row,flags)
                possible=[x for x in product(*(levels if b else [v] for v,b in zip(row,flags)))]
                cols=list(zip(*(sc.components(*x)[-3:] for x in possible),strict=True))
                self.assertEqual(r[-6:-3],tuple(map(min,cols)))
                self.assertEqual(r[-3:],tuple(map(max,cols)))

    def test_interior_optimum(self):
        # With o=0 and z=2/3, h=2/3 maximizes 2r-g, above either endpoint.
        v=sc.record((0,F(2,3),1),(0,0,1))
        self.assertEqual(v[-1],F(2,3))
        self.assertGreater(v[-1],max(sc.components(0,F(2,3),j)[-1] for j in (0,1)))

    def test_aggregate_ratios(self):
        z=sc.summarize(sc.vector_sum([sc.components(0,1,1),sc.components(0,1,0)]))
        self.assertEqual((z["gross_share"],z["net_share"]),("1","2"))
        z=sc.summarize(sc.components(1,0,1))
        self.assertNotIn("gross_share",z)
        self.assertNotIn("net_share",z)
        z=sc.summarize(sc.components(0,1,F(3,4)))
        self.assertEqual(z["net_share"],"4/3")

    def test_exact_ranks(self):
        raw=list(product(range(3),repeat=3))
        freq=np.asarray([[r.count(i) for i in range(3)] for r in raw],dtype=np.int16)
        for col in ([F(0)]*3,[F(-27,103),F(11,100003),F(2,3)],
                    [F(1,2**135+5),F(-1,2**139+1),F(17,5)]):
            center=sum(col)/3
            actual=sorted(abs(sum(col[i] for i in r)/3-center) for r in raw)
            for j in (1,12,21,27):
                v,q,l,h=sc.distribution(col,freq,j)
                self.assertEqual((v,q),(center,actual[j-1]))
                self.assertEqual((l,h),(actual.index(q),actual.index(q)+actual.count(q)))

    def test_law_keeps_empty_pairs(self):
        hist=[Counter([0,-1,1]),Counter([2,0]),Counter([0])]
        v=sc.mass_band(hist,dict(net=2,low=1,high=3),sc.DENOM)
        self.assertEqual(v["total"],3**3*2**2)
        mass=sorted(abs(sum(a)+sum(b)-2) for a in product([0,-1,1],repeat=3)
                    for b in product([2,0],repeat=2))
        self.assertEqual(v["radius"],mass[107])
        self.assertEqual(v["sign"],0)
