"""Off-line checks of every binary transition and both realizations of the independent quotas."""
import sys
from itertools import product
from pathlib import Path
import unittest
from analysis import sides
from rerun.jobs import plan
from rerun.sides import geometry
from side_design import formula,contrasts

class Sides(unittest.TestCase):
    def test_effects(self):
        for a,b,c,d in product((0.,.1,1.),repeat=4):
            r=sides.compare((a,b,c,d))
            self.assertEqual(tuple(r),sides.TERMS)
            self.assertAlmostEqual(r['both'],r['selected_mean']+r['other_mean'])
            self.assertAlmostEqual(r['interaction'],(d-b)-(c-a))
            self.assertAlmostEqual(r['interaction'],r['selected_high']-r['selected_low'])
            self.assertAlmostEqual(r['selected_mean'],(d-a+b-c)/2)
            self.assertAlmostEqual(r['other_mean'],(d-a-b+c)/2)

    def test_permutation(self):
        for d in (0,1):
            for i in range(16):
                r=dict(slot=d,annotated=1-d,score=[int(k==i) for k in range(16)],
                       old=[0]*8,different=[0]*8)
                e=sides.row_effects(r)
                assert len(sides.CONTRASTS)==len(set(contrasts()))==19
                for n,t in enumerate(sides.LEVELS):
                    for j,k in enumerate(sides.MASS):
                        self.assertEqual(e[k+'.'+t],int(i==4*n+2*d+j))
                self.assertEqual(e['change.both'],e['change.selected']+e['change.other'])

    def test_geometry(self):
        for n in (384,768):
            cells=geometry([[1]*n,list(range(n))],n)
            for unit,k in zip(cells,sides.LEVELS):
                a,b=formula(n,k)['physical']
                self.assertEqual(unit['ids'][0],list(range(a))+list(range(2*n-b,2*n)))
                self.assertEqual(unit['ids'][1],list(range(b))+list(range(2*n-a,2*n)))
                self.assertEqual([sum(v[1:]) for v in unit['actions']],[n]*4)

    def test_history_required(self):
        for d,m,part in product('hcd','37',('sm','eval')):
            job='sd'+d+part+m
            keys=[t.key for t in plan([job])]
            self.assertIn('k'+d+part+m,keys)
            self.assertEqual(keys[-1],job)

if __name__=='__main__':unittest.main()
