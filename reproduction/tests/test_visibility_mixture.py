"""Tiny exhaustive checks of the fixed-study mixture calculation."""
from itertools import product
from fractions import Fraction as F
import unittest
from analysis import visibility_mixture as mix


class MixtureTests(unittest.TestCase):
    def test_joint_outcomes(self):
        base=(0,1,0,0,1,0,1,1)
        for arm in mix.CANDIDATES:
            for flags in ((1,)*8,(0,)*8,(0,1,0,1,1,0,1,0)):
                actual=mix.values(base,flags,arm)
                want=set()
                for a in product(range(2),repeat=8):
                    if any(not f and v!=w for v,w,f in zip(a,base,flags,strict=True)):continue
                    gain=int(a[0]<a[7])
                    want.add((gain,a[arm]-a[1],(a[arm]-a[1]) if gain else 0))
                self.assertSetEqual(actual,want)

    def test_same_deletion(self):
        pair=[{(1,1,1)},{(0,-1,0)}]
        self.assertSetEqual(mix.couple(pair,False),{(1,0,1),(0,0,0)})
        self.assertSetEqual(mix.couple(pair,True),{(1,0,1)})

    def test_different_witnesses(self):
        menus=[{(1,1,1),(2,0,0),(2,1,1)}, {(1,1,1),(1,-1,-1),(0,0,0)},
               {(0,1,0),(1,0,0),(1,-1,-1)}]
        for n in range(1,4):
            points=[tuple(map(sum,zip(*q))) for q in product(*menus[:n])]
            h=mix.envelope(menus[:n])
            self.assertEqual(set(h),{z for x,y,z in points})
            for k,t in h.items():
                rows=[(x,y) for x,y,z in points if z==k]
                self.assertEqual(t,(min(y for x,y in rows),min(x for x,y in rows),max(x for x,y in rows)))
            d=mix.report(h)
            self.assertEqual(F(d["fraction"]),min(F(z,x) for x,y,z in points))
            self.assertEqual(d["least_triple"],min(y+2*z for x,y,z in points))

    def test_utility(self):
        self.assertIsNone(mix.prices([(0,-1)]))
        self.assertIsNone(mix.prices([(-1,1),(2,-3)]))
        self.assertEqual(mix.prices([(0,0),(-2,5),(2,-3)]),
                         {"lower":"5/2","upper":"7/2","flat_tie":True})
        self.assertEqual(mix.prices([(1,-2),(-1,2)]),
                         {"lower":"3","upper":"3","flat_tie":False})
        self.assertEqual(mix.prices([(3,-5),(1,2)]),
                         {"lower":"8/3","upper":None,"flat_tie":False})

    def test_strict_denominator(self):
        with self.assertRaises(ValueError):mix.report(mix.envelope([{(0,0,0),(2,0,0)}]))

    def test_study(self):
        d=mix.main()
        s=d["mixtures"]["101"]
        self.assertEqual(s["fraction"],"1/37")
        self.assertEqual(s["tie_at_lower"],["U_with"])
        self.assertEqual(s["prices"],{"lower":"12","upper":None,"flat_tie":False})
        self.assertEqual(d["mixtures"]["100"]["fraction"],"-5/41")
        self.assertIsNone(d["mixtures"]["100"]["prices"])
        for t,p in d["cells"].items():
            for z in p.values():
                self.assertEqual(z["101"]["least_g"],z["100"]["least_g"])
                self.assertGreater(z["101"]["least_k"],0)
        self.assertEqual([z[0:2] for z in d["cells"]["U"]["with"]["101"]["frontier"] if z[0]==1],
                         [[1,-11]])
