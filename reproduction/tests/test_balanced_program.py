"""Exhaustive permutation and grade checks on small menus."""
from fractions import Fraction
from itertools import permutations,product
import math
import random
import unittest
from analysis import balanced_program as dp


def brute(grades,items,cap):
    n=len(grades)
    possible=[]
    for order in product(range(len(items)),repeat=n):
        plan=tuple(items[j] for j in order)
        if sum(plan)>cap:continue
        gain=lambda seq:sum(Fraction(grades[i][j]) for i,j in zip(seq,order))/n
        targeted=gain(range(n))
        # Each question permutation is equally likely, including those that give the same score.
        blind=sum(map(gain,permutations(range(n))))/math.factorial(n)
        possible.append((sum(plan),plan,blind,targeted))
    out={}
    for j,key in enumerate(('P','F'),2):
        out[key]={}
        for tag in ('cap','exact','zero'):
            opts=[v for v in possible if tag=='cap' or v[0]==(0 if tag=='zero' else cap)]
            if not opts:
                out[key][tag]=None
                continue
            b,path,*_=best=min(opts,key=lambda v:(-v[j],v[0],v[1]))
            out[key][tag]=dict(spend=b,score=float(best[j]),path=list(path),sites=384*n+2*b)
    return out


class TestDistribution(unittest.TestCase):
    def test_brute(self):
        rng=random.Random(911)
        for n in range(1,5):
            for C in ((0,1,2,4),(0,3,4),(0,2,4)):
                for cap in (0,3,5):
                    g=[[rng.choice((0.,.55,.7,.8,1.)) for _ in C] for _ in range(n)]
                    self.assertEqual(dp.envelopes(g,C,cap,True),brute(g,C,cap))

    def test_targeting(self):
        a=dp.envelopes([[0.,1.],[1.,1.]],(0,1),1)
        self.assertEqual(a['P']['cap']['score'],.75)
        self.assertEqual(a['F']['cap']['score'],1.)
        self.assertEqual(a['F']['cap']['path'],[1,0])
        self.assertEqual(a['P']['cap']['path'],[0,1])

    def test_free_tie_and_holes(self):
        v=dp.envelopes([[1,0,1],[1,0,1]],(0,1,2),1)
        for m in ('P','F'):
            self.assertEqual(v[m]['cap']['spend'],0)
            self.assertEqual(v[m]['exact']['score'],.5)
        q=dp.envelopes([[.5,.5],[.5,.5]],(0,2),2)
        for m in ('P','F'):
            self.assertEqual(q[m]['cap']['spend'],0)
            self.assertEqual(q[m]['exact']['path'],[0,2])
        self.assertIsNone(dp.envelopes([[.5,.5]],(0,3),2)['P']['exact'])

    def test_precision(self):
        # A sum can round to the same float with a strictly better exact numerator.
        a=dp.envelopes([[1.,1.],[.5,math.nextafter(.5,1.)]],(0,1),1)
        for state in ('P','F'):self.assertEqual(a[state]['cap']['path'],[0,1])

    def test_study_sizes(self):
        rng=random.Random(887)
        for n in (1,2,3,4,5,6,7,8,9,10,11,12,14,17):
            c=dp.menu(n)
            plan=dp.spread(n)
            self.assertEqual(sum(384+2*j for j in plan),384*(n+1))
            self.assertEqual(set(plan),{192//n,-(-192//n)})
            self.assertTrue(set(dp.OLD)<=set(dp.ANCHORS)<=set(c))
            vals=[[rng.random() for _ in c] for _ in range(n)]
            s=dp.solve(vals,c,True,True)
            if n==1:self.assertEqual(s['spread'],s['wide'])
            if n==2:self.assertEqual(s['spread'],s['extra'])
            self.assertLessEqual(s['spread'],s['ceilings']['whole']['P']['cap']['score']+1.e-12)
            self.assertEqual(s['ceilings']['whole']['P']['exact']['sites'],384*(n+1))

    def test_bad(self):
        for n in (0,-1,1.4,False):
            with self.assertRaises(AssertionError):dp.menu(n)
        for g,c in (([[0,1]],(0,0)),([[1]],(1,)),([[0,1]],(0,)),([[float('nan')]],(0,)),
                    ([[0,-.1]],(0,1)),([[1.01]],(0,)),([[1,0,1]],(0,2,1)),([],(0,))):
            with self.assertRaises(AssertionError):dp.envelopes(g,c)


if __name__=='__main__':unittest.main()
