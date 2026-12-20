"""Exact arithmetic checks of the retrieval envelope and its outcome-dependent witnesses."""
from fractions import Fraction as F
from itertools import product
import unittest

from analysis.retrieval import (EFFECTS,KEYS,profile,placement,bound,certify,real_slots,
                                witnesses,weight_map)


class TestRetrieval(unittest.TestCase):
    def test_half_steps(self):
        weights=(F(1,6),F(3,6),F(2,6))
        # Express each weight as integer multiples of one sixth.
        for gains in product((-1,0,1),repeat=3):
            vals=[(F(k,2),F(-k,2)) for k in gains]
            for e in range(7):
                a=bound(vals,weights,F(e,6))
                candidates=[sum((F(1)-F(2*q,r))*t*w for q,r,(t,f),w in
                                zip(assignment,(1,3,2),vals,weights))
                            for assignment in product(range(2),range(4),range(3))
                            if sum(assignment)<=e]
                self.assertEqual(min(candidates),a[1])
                if a[2] is None:
                    self.assertLessEqual(a[0],0)
                else:
                    self.assertEqual(a[1]>0,1-F(e,6)>a[2])

    def test_errors(self):
        for v,w,e in [(((1,2),),(F(1,2),),0),(((1,2),),(F(1),),-1),(((1,2),),(),0)]:
            with self.assertRaises(ValueError):
                bound(v,w,e)
        slots=real_slots()
        self.assertEqual(dict(profile(slots)['raw']),{(0,0):367,(0,1):68,(1,0):58,(1,1):341})
        self.assertEqual(sum(weight_map()['component']),1)
        with self.assertRaises(ValueError):
            profile(slots[:-1])
        with self.assertRaises(ValueError):
            certify('menu',slots)
        for k,p in witnesses().items():
            self.assertGreater(certify(k,p)['minimum'],0)
            p[0]=1-p[0]
            with self.assertRaises(ValueError):
                certify(k,p)

    def test_safeguards(self):
        for key in KEYS:
            for k in EFFECTS:
                vals=placement(key,k,'score')
                self.assertGreaterEqual(vals['actual'],vals['per_component'])
                self.assertGreaterEqual(vals['per_component'],vals['weighted'])
            for field in ('score','strict'):
                for k in ('O-B','O-M'):
                    v=placement(key,k,field,'low')
                    self.assertGreater(v['weighted'],0)
            self.assertGreater(placement(key,'C-M','score','low')['per_component'],0)
            self.assertGreater(placement(key,'O-Wmax','score')['per_component'],0)

if __name__=='__main__':
    unittest.main()
