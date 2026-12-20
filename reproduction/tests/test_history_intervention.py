"""Synthetic controls on assignment, enumeration, resampling and panel structure."""
import unittest
from copy import deepcopy
import numpy as np
from analysis import history_primary as t
from analysis import history_panel as p
from rerun import tail_controls as v


class Histories(unittest.TestCase):
    def test_support_roles_and_donors(self):
        g=np.random.default_rng(160)
        for weights in (np.ones((2,384)).tolist(),g.integers(0,30,(2,384)).tolist()):
            for k in (96,384):
                plans=[v.physical(weights,k,d) for d in (0,1)]
                for plan in plans:
                    ph=plan['physical']
                    self.assertEqual([s['name'] for s in ph],list(p.SITES))
                    for j in range(2):
                        self.assertEqual(ph[j]['keep'],ph[2+j]['keep'])
                        self.assertEqual(ph[j]['keep'],sorted(ph[4+j]['values']))
                        self.assertEqual(len(set(ph[j]['keep'])-set(ph[6+j]['keep'])),36 if k==96 else 48)
                        self.assertLessEqual(set(ph[j+2]['values']),set(plan['core']))
                    self.assertEqual(len(plan['core']),k*5//8)
                    self.assertGreaterEqual(v.columns(plan)[1],15)

    def test_actions(self):
        self.assertEqual(len(p.layout()),162)
        for k in p.WIDTHS:
            batch=v.schedule(k)
            self.assertEqual([len(x) for x in v.counts(k)],[24,24,20])
            self.assertEqual([z['name'] for z in batch['full'][0]],list(p.EXPOSE))
            for d in (0,1):
                rows=[z for z in batch['compact'] if z['d']==d]
                self.assertEqual([q['name'] for q in rows],list(p.CACHE))
                for x in rows+batch['full'][d]:
                    self.assertEqual(x['action'][1+d],(192,336)[int(x['name'][-1])])
                    self.assertEqual(sum(x['action'][1:]),384)

    def test_projection(self):
        a=dict(normal=25.,setup=5.,extra=50.,peak_MB=12000,wall=90)
        pairs={'3b':a,'7b':dict(a,normal=35.,wall=110)}
        self.assertTrue(v.d.project(pairs)['fits'])
        self.assertFalse(v.d.project(pairs,12000)['fits'])
        self.assertTrue(v.d.project(dict(pairs,**{'3b':dict(a,normal=55.,wall=135)}))['fits'])
        for values in [dict(peak_MB=23000),dict(normal=56.,wall=135)]:
            q=deepcopy(pairs)
            q['3b'].update(values)
            self.assertFalse(v.d.project(q)['fits'])

    def test_enumeration(self):
        g=np.random.default_rng(69)
        for j in range(5):
            terms,keys=t.formula(j)
            values={k:g.integers(0,2,11) for k in [*terms,*keys]}
            flags={k:g.integers(0,2,11).astype(bool) for k in values}
            for z in flags.values():z[0]=True
            a,b=t.family_range(j,values,flags)
            q,n=t.exhaustive(j,values,flags)
            self.assertGreaterEqual(n,2**len(flags))
            self.assertTrue(np.array_equal(q,np.stack([a,b],axis=1)))
            y=t.evaluate(j,values)
            self.assertTrue(np.all((a<=y)&(y<=b)))

    def test_recompute_membership(self):
        x={(96,k):np.array([0,1]) for k in ('U0','V1')}
        x[96,'V0']=np.array([0,1])
        x[96,'copyV0']=np.array([1,0])
        flags={key:np.array([True,True]) if key[1] in ('U0','V1') else np.zeros(2,bool) for key in x}
        self.assertEqual(t.evaluate(0,x).tolist(),[0,0])
        lo,hi=t.family_range(0,x,flags)
        self.assertEqual(lo.tolist(),[-2,0])
        self.assertEqual(hi.tolist(),[0,2])

    def test_resampling(self):
        mat=np.arange(p.G,dtype=np.int64)[:,None]*np.array([[1,-2,0,5]])
        answer=t.bootstrap(mat,1067)
        g=np.random.Generator(np.random.PCG64(261349))
        independent=np.asarray([np.bincount(g.integers(p.G,size=p.G),minlength=p.G)@mat for _ in range(1067)])
        self.assertTrue(np.array_equal(answer,independent))
        self.assertTrue(np.array_equal(answer[:,0]*-2,answer[:,1]))

    def test_simultaneous_and_constant(self):
        names=[k+'.'+q for k in '37' for q in t.NAMES]
        records=np.zeros((p.N,10),np.int64)
        records[0,:5]=2
        draws=np.zeros((100000,10),np.int64)
        draws[:95000,:5]=4
        draws[95000:,:5]=10
        summary=t.summarize(names,records,[dict(numerator=int(y),lower=0,upper=2) for y in records.sum(0)],draws)
        s=summary['estimates']
        self.assertAlmostEqual(s[names[0]]['lo'],0.)
        self.assertEqual(s[names[-1]]['sign'],'constant')
        self.assertNotIn('hi',s[names[-1]])
        self.assertFalse(s[names[-1]]['meets'])
