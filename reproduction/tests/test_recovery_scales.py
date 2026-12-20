"""Validate clipping, monotone transforms, group weights and simultaneous families."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from analysis import recovery_scales as r
from analysis import recovery_across as s
from recovery_audit import audit,read_csv


def h(row):
    b,m,c,o=row
    return max(min(m,o)-b,0)-max(min(c,o)-b,0)


class GainScales(unittest.TestCase):
    def test_assignments(self):
        fixed=(0.,.5,1.)
        # Each grade is either pinned to a grid value or free to change.
        for state in product((*fixed,None),repeat=4):
            free=np.array([x is None for x in state])
            raw=np.array([.35 if x is None else x for x in state])
            opts=list(product(*(fixed if x is None else (x,) for x in state)))
            lo=r.extreme(raw,free,False)
            hi=r.extreme(raw,free,True)
            for p in (0.,.125,.5,.875,1.):
                transform={0.:0.,.5:p,1.:1.}
                def f(vals):return h([transform[t] for t in vals])
                scores=[f(q) for q in opts]
                self.assertEqual((f(lo),f(hi)),(min(scores),max(scores)))
            self.assertLessEqual(h(lo),h(raw))
            self.assertLessEqual(h(raw),h(hi))

    def test_same_threshold(self):
        # Both widths pay one up to .5. Changing the threshold separately
        # would invent a difference of one where none is possible.
        v=np.array([[[0.,.5,0.,1.]],[[0.,1.,0.,.5]]])
        mask=np.zeros_like(v,bool)
        for upper in (False,True):
            self.assertEqual(r.restrict(v,mask,[F(1)],upper),(0.,0.))
        mask[1,0,3]=True
        self.assertEqual(r.restrict(v,mask,[F(1)],True),(.5,1.))
        self.assertEqual(r.restrict(v,mask,[F(1)],False),(-.5,-1.))

    def test_shared_grade(self):
        # The common interval is (.25,.75]. The two exclusive successes
        # exchange identities there, contributing 1 to the change.
        cases=np.array([[[0.,0.,1.,.75]],[[0.,0.,0.,1.]],[[.25,1.,0.,1.]]])
        overall,on_gain,shared=s.conditional(cases)
        np.testing.assert_array_equal(overall[:,0],[-1.,0.,1.])
        np.testing.assert_array_equal(on_gain[:,0],[-.75,0.,.75])
        np.testing.assert_array_equal(shared[:,0],[1.,.75])
        v=audit([('g','r',i+1,*z[0]) for i,z in enumerate(cases[[0,2]])])['change']
        self.assertEqual((v['entering'],v['leaving'],v['same_gains']),(.25,.25,1.))

    def test_weights_and_signs(self):
        x=np.array([[[0.,0.,0.,1.]]*3,[[0.,1.,0.,1.],[0.,0.,1.,1.],[0.,0.,1.,1.]]])
        z=s.threshold(x,[F(1,2),F(1,4),F(1,4)])
        self.assertEqual((z['integral'],z['signs']),(0.,[0]))
        self.assertEqual(s.threshold(x,[F(1,3)]*3)['signs'],[-1])
        self.assertEqual(s.holm(dict(q=.125,p=.03125,u=.125,v=.875)),
                         dict(p=.125,q=.375,u=.375,v=.875))

    def test_example(self):
        root=Path(__file__).resolve().parents[1]
        src=root/'example'/'recovery.txt'
        with src.open(newline='') as inp:
            out=audit(read_csv(inp))
        self.assertEqual(out['change']['forward'],.5)
        self.assertEqual(out['change']['net'],1.)
        text=subprocess.check_output([sys.executable,'-B',str(root/'recovery_audit.py'),
                                       str(src),'--summary'],text=True)
        self.assertIn('3 requests in 2 groups',text)
        self.assertIn('Change on gains +1.0000',text)

    def test_rescaled_ratio(self):
        from analysis import gain_ratios as r
        groups=np.array([0,1,1])
        sizes=np.bincount(groups)
        # The first request carries half the total weight. The two others
        # always remain gains, with neither individual action succeeding.
        idle=[0.,0.,0.,1.]
        y=np.array([[idle,idle,idle],[[0.,1.,0.,1.],idle,idle]])
        z=r.order(y,sizes,groups)
        self.assertEqual(z['verdict'],'positive')
        self.assertEqual(z['step_low'],.5)
        y[1,0]=[0.,.5,1.,1.]
        z=r.order(y,sizes,groups)
        self.assertEqual(z['verdict'],'counterexample')
        self.assertEqual(z['step_low'],-.5)
        self.assertEqual(z['step_at_low'],1.)
        self.assertEqual(z['entries'],3)

    def test_full_ratio_replay(self):
        from analysis import gain_ratios as r
        z=r.family('score',1000)
        self.assertEqual(z['ratios']['positive'],16)
        self.assertEqual(z['adjacent']['zero'],1)
        self.assertEqual(len(z['paths']),16)
        for k,v in z['paths'].items():
            self.assertEqual(v['scales']['verdict'],
                'counterexample' if k=='kdeval7.native' else 'positive')
            levels=list(v['levels'].values())
            d=levels[-1]['on_gains']-levels[0]['on_gains']
            self.assertAlmostEqual(d,v['mass_component']+v['ratio_component'])


if __name__=='__main__':unittest.main()
