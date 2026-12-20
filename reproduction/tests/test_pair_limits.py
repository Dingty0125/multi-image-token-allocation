"""Exhaustive small-table tests of sharp endpoints for binary grades."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product, combinations_with_replacement
import unittest

import control_agreement as ag
import pair_limits as pl


def extrema(rows):
    return [[min(x),max(x)] for x in zip(*rows,strict=True)]


def exhaust(n):
    # Each row is the direct answer for one observed gain. Aggregate every
    # possible finite histogram before comparing with a projection formula.
    rows=[]
    for k,s,v,w in product((0,1),repeat=4):
        p,q=v-k,s-w
        shift=q-p
        rows.append((k,s,v,w,k*s,k*v,k*w,s*v,s*w,v*w,
                     p*(k!=s),q*(k!=s),shift*(k!=s),shift*(k==s),
                     k*s*v,k*s*w,k*s*(v+w),k*s*(v-w)))
    small,medium,large=[defaultdict(list) for _ in range(3)]
    size=0
    for g in range(n+1):
        for table in combinations_with_replacement(rows,g):
            a=tuple(map(sum,zip(*table,strict=True))) if g else (0,)*18
            for out,off,d in ((small,4,14),(medium,5,14),(large,10,18)):
                out[(g,)+a[:off]].append(a[10:d])
            size+=1
    for (g,k,s,v,w),values in small.items():
        bounds=ag.marginal_bounds(g,k,s,v,w,counts=True)
        bounds.pop("mass_differ")
        assert list(bounds.values())==extrema(values)
    for (g,k,s,v,w,ks),values in medium.items():
        cells=dict(zip(ag.BITS,(g-k-s+ks,s-ks,k-ks,ks)))
        assert list(ag.bounds(cells,v,w).values())==extrema(values)
    for (g,k,s,v,w,ks,kv,kw,sv,sw,vw),values in large.items():
        cells=dict(zip(ag.BITS,(g-k-s+ks,s-ks,k-ks,ks)))
        args=(v,w,kv,sv,kw,sw,vw)
        bounds=pl.components(cells,*args,counts=True)
        p=pl.projections(list(cells.values()),*args,counts=True)
        assert list(bounds.values())+list(p.values())==extrema(values)
    return [size,len(small),len(medium),len(large)]


class PairTest(unittest.TestCase):
    def test_all_four(self):
        self.assertEqual(exhaust(4)[0],4845)

    def test_half_only(self):
        # Six perfectly balanced pairwise tables on four equal atoms are
        # consistent with divisible mass. Four balanced binary columns cannot
        # all be pairwise independent with four rows.
        args=([1,1,1,1],2,2,1,1,1,1,1)
        with self.assertRaises(ValueError):pl.projections(*args,counts=True)
        out=pl.projections(*args)
        self.assertEqual(out["KSV"],[0,1])
        self.assertEqual(out["sum"],[F(1,2),F(3,2)])
        self.assertEqual(out["difference"],[-F(1,2),F(1,2)])
        scaled=pl.projections([2]*4,4,4,2,2,2,2,2,counts=True)
        for k in out:self.assertEqual([2*x for x in out[k]],scaled[k])

    def test_invalid(self):
        with self.assertRaises(ValueError):ag.marginal_bounds(2,2,1,1,3)
        with self.assertRaises(ValueError):ag.marginal_bounds(2,2,1,1,.25,True)
        with self.assertRaises(ValueError):pl.projections([1,0,0,0],1,1,0,0,0,0,0)
        with self.assertRaises(ValueError):pl.projections([1,1,1],1,1,0,0,0,0,0)
        with self.assertRaises(ValueError):pl.projections([1,1,1,1],1,1,0,0,-1,0,0)
        with self.assertRaises(ValueError):pl.projections([1,0,0,0],.2,0,0,0,0,0,0,counts=True)
        with self.assertRaises(ValueError):pl.projections([1,0,0,0],1,1,1,0,0,0,1)
        with self.assertRaises(ValueError):ag.partition([[0]*4]*3)
        with self.assertRaises(ValueError):ag.partition([[-1]*4]*4)
        with self.assertRaises(ValueError):ag.partition([[.5]*4]*4,counts=True)


if __name__=="__main__":
    unittest.main()
