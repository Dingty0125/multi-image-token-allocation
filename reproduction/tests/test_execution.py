"""Timing, allocation prices and the separate ordinary-answer validation family."""
import unittest
import random

try:
    import numpy as np
    from analysis import execution as a
    from rerun.execution import checks,KV3
    from preview_design import reader_ids,priority,procedure,permutations
    from fraction_design import planner
except ModuleNotFoundError as e:
    if e.name!='numpy':raise
    np=None


@unittest.skipIf(np is None,'numpy')
class TestRun(unittest.TestCase):
    def test_masks(self):
        rng=random.Random(51)
        for _ in range(5):
            weights=[[rng.randrange(10) for _ in range(768)] for _ in range(2)]
            ref=planner(weights)
            orders=priority(weights)
            for act in a.ARMS:
                k,p=procedure(act)
                if act!='dense':self.assertEqual(k+p,int(act[1:]))
                for d in ((0,1) if p else (None,)):
                    ids=reader_ids(act,orders,d)
                    checks(act,k,p,d,ids,ref)
                    if p:
                        self.assertEqual(sum(t//768==d for t in ids),7*k//8)
                        with self.assertRaises(AssertionError):checks(act,k,p,1-d,ids,ref)
                    if act!='dense':
                        self.assertEqual(sorted(set(ids)),ids)
                        self.assertEqual(k,len(ids))

    def test_rotations(self):
        for i in range(32):
            orders=permutations(i)
            self.assertEqual(len(orders),4)
            self.assertEqual(len({tuple(t) for t in orders}),4)
            for name in a.ARMS:
                self.assertEqual(sum(t.index(name) for t in orders),16)

    def test_times(self):
        def sample(i,j,k):
            p,q=procedure(a.ARMS[j])
            ns=[1000*(1+t+i*j+12*j+k) for t in range(6)]
            return dict(ns=ns,peak=2**20*(117+3*j+k+i),base=2**20*(101+j+i),
                        kv=(p+30)*KV3,reader=p,reader_text=30,preview=q,preview_text=84 if q else 0)
        arms=[[[sample(i,j,k) for k in range(4)] for j in range(9)] for i in range(32)]
        groups=[dict(group=i,arms=t) for i,t in enumerate(arms)]
        report=a.timing(dict(name='ptdev3',rows=groups,copies={}))
        self.assertEqual(len(report['joint']['scores']),24)
        for j,act in enumerate(a.ARMS):
            u=report['mean'][act]
            self.assertAlmostEqual(u['first_ms'],.001*5*(3+15.5*j+12*j+1.5))
            self.assertAlmostEqual(u['four_ms'],.001*6*(3.5+15.5*j+12*j+1.5))
            self.assertAlmostEqual(u['peak_added_mib'],17.5+2*j)
        self.assertAlmostEqual(report['joint']['scores']['peak_added_mib.S576-L576']['est'],-2.)
        self.assertNotIn('sim_hi',report['joint']['scores']['peak_added_mib.S576-L576'])
        self.assertTrue(report['joint']['scores']['first_ms.S768-B768']['sim_lo']>0)

    def test_grades(self):
        rows=[]
        def scores(i,j):
            return dict(score=[float((i+j+u)%3==0) for u in range(9)],tie=[0]*9,cap=[0]*9)
        for i in range(834):
            rows.append(dict(group=i%173,same=[0]*9,live=scores(i,0),prior=scores(i,1)))
        z=a.scores(dict(name='paeval3',groups=173,rows=rows),'score')
        refs={v:np.array([np.mean([q[v]['score'] for q in rows if q['group']==i],axis=0)
                          for i in range(173)]).mean(0) for v in ('live','prior')}
        self.assertEqual(len(z['joint']['scores']),16)
        for term in a.TERMS:
            i,j=[a.ARMS.index(k) for k in term.split('-')]
            d={v:x[i]-x[j] for v,x in refs.items()}
            y=z['joint']['scores']
            self.assertAlmostEqual(y['live.'+term]['est'],d['live'])
            self.assertAlmostEqual(y['change.'+term]['est'],d['live']-d['prior'])


if __name__=='__main__':unittest.main()
