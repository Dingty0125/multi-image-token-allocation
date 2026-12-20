"""Direct conditional averaging and single-key perturbations for fixed selector counts."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from random import Random
import unittest
from test_pairing_bounds import two,sets,direct
try:
    import numpy as np
    from analysis import choice_counts as c, four_requests as sw, count_projection as calc
except ModuleNotFoundError as err:
    if err.name!='numpy':raise
    np=None


def mean(v):return sum(v)/len(v)


def brute(grades,h,l):
    """Enumerate supplier bits as well as all index permutations, separately by singleton."""
    d,n=len(grades),len(grades[0])
    types=list(zip(*h,strict=True))
    result=[]
    for u in (range(n) if n%2 else [None]):
        values=[]
        groups=defaultdict(list)
        for path in sets([i for i in range(n) if i!=u]):
            sig=tuple(sorted(tuple(sorted((types[i],types[j]))) for i,j in path))
            y=direct(grades,h,l,u,path)
            groups[sig].append(y)
            values.append(y)
        avg=mean(values)
        explained=sum(len(v)*(mean(v)-avg)**2 for v in groups.values())/len(values)
        residual=sum(sum((t-mean(v))**2 for t in v) for v in groups.values())/len(values)
        result.append((avg,explained,residual))
    return tuple(map(mean,zip(*result,strict=True)))


@unittest.skipIf(np is None,'needs NumPy')
class Counts(unittest.TestCase):
    def test_rational_checks(self):
        gen=Random(744)
        for n,d,p in product(range(1,8),(1,2),(2,3)):
            for rep in range(2):
                x=[[[gen.choice((.1,.5,.7,1.,0.)) for _ in range(p+3)] for _ in range(n)] for _ in range(d)]
                h=[[gen.randrange(p) for _ in range(n)] for _ in range(d)]
                l=[[gen.randrange(p) for _ in range(n)] for _ in range(d)]
                observed=c.split(x,h,l)
                self.assertEqual(tuple(observed[k] for k in ('mean','count','within')),brute(x,h,l))
                self.assertEqual(observed['total'],observed['count']+observed['within'])
                self.assertGreaterEqual(observed['classes'],observed['conditions'])

    def test_changing_only_the_short_answer(self):
        h=[0,0,0,0,1]
        v=two(h,[0.,.5,.1,.8,0.])
        x=c.split([v],[h],[h])
        y=c.split([v],[h],[[1-i for i in h]])
        self.assertNotEqual(x['mean'],y['mean'])
        self.assertEqual(x['within'],y['within'])
        self.assertEqual(x['count'],y['count'])
        self.assertGreater(x['within'],0)

    def test_binary_regimes(self):
        a=[0,0,0,1]
        b=[0,0,1,1]
        t=c.split([two(a,[0.,.5,1.,0.])],[a],[a])
        self.assertEqual(t['count'],0)
        self.assertEqual(t['within'],F(1,384))
        z=c.split([two(b,[0.]*4)],[b],[b])
        self.assertEqual(z['count'],F(1,18))
        self.assertEqual(z['within'],0)
        same=c.split([two(a,[.5,.5,.5,0.])],[a],[a])
        self.assertEqual(same['mean'],t['mean'])
        self.assertEqual(same['total'],0)

    def test_joint_counts_are_more_informative(self):
        h=[[0,0,0,1],[0,0,1,0]]
        v=[[[0]*5 for _ in range(4)] for _ in range(2)]
        v[0][0][1]=1
        z=c.split(v,h,h)
        self.assertEqual(z['count'],F(1,4608))
        self.assertEqual(z['within'],F(1,1536))
        self.assertEqual(z['total'],F(1,1152))
        self.assertEqual(z['classes'],2)
        same=[h[0],h[0]]
        v[1]=[[1-k for k in r] for r in v[0]]
        self.assertEqual(c.split(v,same,same)['total'],0)

    def test_binary_cache_qualification(self):
        h=[[0,0,0,1]]
        def total(t):
            v=[[[0]*5 for _ in range(4)]]
            v[0][1][1]=1
            v[0][0][1]=t
            return c.split(v,h,h)['total']
        self.assertEqual(total(0),total(1))
        self.assertEqual(total(1),F(1,288))
        self.assertEqual(total(.5),F(1,384))

    def test_distinct_donor_slots(self):
        gen=Random(79)
        for d,n,p in product((1,2),(4,5,6),(2,3)):
            for _ in range(3):
                h=[[gen.randrange(p) for _ in range(n)] for _ in range(d)]
                v=[[[gen.randrange(2)]*(p+3) for _ in range(n)] for _ in range(d)]
                plan=sw.design(h,p)
                self.assertEqual(c.split(v,h,h)['total'],0)
                positive=set()
                for t,i,k in product(range(d),range(n),range(p)):
                    v[t][i][k]^=1
                    if c.split(v,h,h)['total']>0:positive.add((t*n+i)*p+k)
                    v[t][i][k]^=1
                self.assertEqual(positive,set(plan['queries']))
                self.assertEqual(len(positive-set(plan['own'])),plan['extra'])

    def test_null_and_unequal_masses(self):
        a=[0,0,0,1]
        const=dict(c.split([two(a,[.5,.5,.5,0.])],[a],[a]),mass=1.)
        part=dict(c.split([two(a,[0.,.5,1.,0.])],[a],[a]),mass=.5)
        self.assertIsNone(calc.summary([const])['fraction'])
        z=calc.summary([const,part])
        self.assertEqual(z['fraction'],1.)
        self.assertAlmostEqual(z['within_mass'],1/3)
        self.assertAlmostEqual(z['total'],1/1152)


if __name__=='__main__':unittest.main()
