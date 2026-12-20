"""Small synthetic checks for the optional sentinel treatment and gallery permutations."""
from copy import deepcopy
from itertools import product,permutations
from statistics import fmean
from unittest import TestCase,skipIf
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import gallery_choices as g, reserved
    from rerun import reserved as raw


def sample(i,h,target=0):
    return dict(slot=1-h,target=target,group=2,gallery=3,score=[0.,0.,i/4,1.-i/4]+[0.]*8,
                tie=[0]*12,cap=[0]*12,same_input=list(range(12)))


@skipIf(np is None,'NumPy required')
class Gallery(TestCase):
    def test_exhaustive(self):
        for n in range(1,5):
            for h in product((0,1),repeat=n):
                rows=[[sample(i,r)] for i,r in enumerate(h)]
                totals,parts=g.one(rows,'768.score')
                def value(mask):
                    return fmean(i/4 if x else 1-i/4 for i,x in enumerate(mask))
                values=list(map(value,permutations(h)))
                cross=fmean(value(tuple(h[j] for j in choices)) for choices in
                            product(*[[k for k in range(n) if k!=i] for i in range(n)])) if n>1 else .5
                self.assertAlmostEqual(totals['predicted'],value(h))
                self.assertAlmostEqual(totals['shuffled'],fmean(values))
                self.assertAlmostEqual(totals['other'],cross)
                self.assertAlmostEqual(totals['maximum'],max(values))
                self.assertAlmostEqual(totals['minimum'],min(values))
                self.assertAlmostEqual(parts['across'][0]+parts['within'][0],value(h)-.5)
                self.assertAlmostEqual(parts['other'][0],value(h)-cross)
                if n>1:self.assertAlmostEqual(parts['other'][0],parts['within'][0]*n/(n-1))

    def test_duplicated_input_labels(self):
        r=[sample(1,1),sample(2,0,1),sample(3,1,1)]
        collapsed=g.collapse(r,[{'rows':[0,2]}])
        self.assertEqual(collapsed,[[r[0],r[2]],[r[1]]])
        h,x,y,lo,hi=g.observations(collapsed,'page')
        np.testing.assert_array_equal(x,[.5,0.])
        np.testing.assert_array_equal(y,[.5,1.])
        np.testing.assert_array_equal(h,[1.,0.])
        np.testing.assert_array_equal(lo,hi)
        with self.assertRaises(AssertionError):g.collapse(r,[{'rows':[0,1]}])
        with self.assertRaises(AssertionError):g.collapse(r,[{'rows':[0,2]},{'rows':[0,2]}])
        r[2]['gallery']=4
        with self.assertRaises(AssertionError):g.collapse(r,[{'rows':[0,2]}])

    def test_singleton(self):
        rows=[[sample(1,1)]]
        totals,parts=g.one(rows,'768.score')
        self.assertEqual(totals['predicted'],totals['shuffled'])
        self.assertEqual(totals['coin'],totals['other'])
        view=g.overview([(2,3,1.,rows)])
        self.assertEqual((view['eligible'],view['eligible_mass'],view['singletons']),(0,0,1))
        self.assertEqual(parts['within'][0],0.)

    def test_flags(self):
        rows=[[sample(0,1)],[sample(1,0)],[sample(3,1)]]
        rows[0][0]['tie'][2]=1
        rows[0][0]['cap'][2]=1
        rows[1][0]['cap'][3]=1
        rows[2][0]['cap'][2]=1
        rows[2][0]['tie'][3]=1
        _,parts=g.one(rows,'768.score')
        extrema={k:[] for k in parts}
        for changes in product((0,1),repeat=4):
            copy=deepcopy(rows)
            for (i,j),v in zip([(0,2),(1,3),(2,2),(2,3)],changes):
                copy[i][0]['score'][j]=v
            _,x=g.one(copy,'768.score')
            for k in parts:extrema[k].append(x[k][0])
        for k in parts:
            self.assertAlmostEqual(min(extrema[k]),parts[k][1])
            self.assertAlmostEqual(max(extrema[k]),parts[k][2])


@skipIf(np is None,'NumPy required')
class Literal(TestCase):
    def test_grade(self):
        self.assertEqual(raw.scores(['None'],' NONE '),((0.,0),(1.,1)))
        self.assertEqual(raw.scores(['nose'],' NoNe '),((0.,0),(.75,0)))
        self.assertEqual(raw.scores(['name'],'NoNe'),((0.,0),(.5,0)))
        self.assertEqual(raw.scores(['sky'],'none'),((0.,0),(0.,0)))
        self.assertEqual(raw.scores(['  '],''),((0.,0),(0.,0)))
        self.assertEqual(raw.scores(['name'],'nose'),((.5,0),(.5,0)))
        self.assertEqual(raw.scores(['name',' abc '],'ABC'),((1.,1),(1.,1)))

    def test_adjustment(self):
        rows=[dict(score=[0.],exact=[0],cap=[0],tie=[0]) for _ in range(834)]
        stats=dict(calls=834,blank=0,sentinel=2,half=0,first_tie=0,length32=0,cap=0,
                   cap_tie=0,new_score=2,new_exact=1)
        delta=[[1,0,1.,1],[6,0,.5,0]]
        for changes in (delta[::-1],[delta[0],[1,0,.5,0]],[delta[0],[13,1,.5,0]],
                        [delta[0],[6,0,.49,0]],[delta[0],[834,0,.75,0]]):
            with self.assertRaises(AssertionError):reserved.revise(deepcopy(rows),changes,stats,['left'])
        reserved.revise(rows,delta,stats,['left'])
        self.assertEqual(rows[6]['score'],[.5])
        self.assertEqual(rows[1]['exact'],[1])
        with self.assertRaises(AssertionError):reserved.revise(rows,delta,stats,['left'])

    def test_interval_boundary(self):
        self.assertEqual(reserved.direction(dict(est=.01,sim_lo=0.,sim_hi=.03)),'unresolved')
        self.assertEqual(reserved.direction(dict(est=.01)),'unresolved')
        self.assertEqual(reserved.direction(dict(sim_lo=-.1,sim_hi=-.02)),'negative')
