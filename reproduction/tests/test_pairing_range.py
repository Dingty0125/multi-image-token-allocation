"""Test grade boxes, analytical control charges and the scope of permission to match."""
from copy import deepcopy
import json,unittest
from itertools import product
from test_pairing_bounds import exhaustive

try:
    import numpy as np
    from test_arrival_stats import synthetic
    from analysis import pairing_range as r, pairing_laws as laws
    from analysis import arrival_stats as prior
except ModuleNotFoundError as e:
    if e.name!='numpy':raise
    np=None


def analytic_controls(z,h,s):
    n=len(h[0])
    row=np.arange(n)
    first=np.mean([v[row,t].mean() for v,t in zip(z,h,strict=True)])
    short=np.mean([v[row,t].mean() for v,t in zip(z,s,strict=True)])
    base,mid,wide=z[:,:,-3:].mean((0,1))
    u=1/n if n%2 else 0.
    return dict(balanced=mid,short=short,widen=(1-u)*(wide+base)/2+u*mid,discard=(1-u)*(first+base)/2+u*short)


@unittest.skipIf(np is None,'needs NumPy')
class Range(unittest.TestCase):
    def test_uncertainty(self):
        rng=np.random.default_rng(3)
        for d,m,n in ((1,2,2),(1,3,5),(2,2,4)):
            h,s=(rng.integers(m,size=(d,n)).tolist() for _ in range(2))
            target=rng.choice([0.,.5,.75,1.],size=(d,n,m+3))
            z=np.repeat(target[...,None],5,axis=-1)
            items=[(0,0,s[0][0]),(d-1,1,h[-1][1]),(0,0,m),(0,1,m+1),(0,n-1,m+2),(0,n-1,0)]
            for j,idx in enumerate(items):
                z[idx][3:]=[0.,1.]
                if j<3:z[idx][1:3]=[0.,1.]
            y,bands,proof=laws.bands(z,h,s)
            self.assertEqual(len(proof),n if n%2 else 1)
            for k in (1,3):
                flags=items[:3 if k==1 else 6]
                test=[]
                for values in product((0.,1.),repeat=len(flags)):
                    x=target.copy()
                    for idx,v in zip(flags,values,strict=True):x[idx]=v
                    lo,hi,_=exhaustive(x.tolist(),h,s)
                    baselines=analytic_controls(x,h,s)
                    test.append([t-v for t in (lo,hi) for v in baselines.values()])
                np.testing.assert_allclose(np.min(test,0),bands[:,k],atol=2.e-15)
                np.testing.assert_allclose(np.max(test,0),bands[:,k+1],atol=2.e-15)

    def test_conditional_charges(self):
        for panel in ('double','triple','window'):
            for spec,t in r.cases(panel,synthetic(panel)):
                n=spec['n']
                if n>7:continue
                readings=t['3.ratio']
                y,grid,trace,ledger=laws.compute(readings,0)
                for k,v in ledger.items():
                    self.assertEqual(v['visual'],576*n)
                    self.assertEqual(v['reader_visual']+v['selector_visual'],v['visual'])
                    self.assertTrue(n<=v['generated']<=32*n)
                self.assertEqual(ledger['lower']['short_calls'],n%2)
                self.assertEqual(ledger['upper']['long_calls'],n//2)
                self.assertEqual(ledger['short']['short_calls'],n)
                for k,v in analytic_controls(readings[0][0,...,0],*readings[-2:]).items():
                    self.assertAlmostEqual(y[k],v)

    def test_scoring_flags(self):
        base=[.5,.5,32,0,0,0,0,0]
        other=[1.,1.,*base[2:]]
        row=prior.boxes([base,other])
        np.testing.assert_equal(row[:,0],[.75,.5,.75,.5])
        np.testing.assert_equal(row[:,1],row[:,0])
        for idx in (3,4,5):
            x=base.copy()
            x[idx]=1
            if idx==4:x[5]=1
            w=prior.boxes([x])
            np.testing.assert_equal(w[:,3:],[ [0.,1.] ]*4)
            if idx==5:np.testing.assert_equal(w[:,1],w[:,0])
            else:np.testing.assert_equal(w[:,1:3],[ [0.,1.] ]*4)

    def test_strict_gates(self):
        z=dict(sim_hi=-.1,sim_lo=-.3,est=-.2)
        a=dict(sim_lo=.1,sim_hi=.3,est=.2)
        t=dict(sim_lo=0.,sim_hi=.4,est=.2)
        b=dict(est=-.1)
        for lo,hi,decision in [(z,z,'robust_negative'),(a,a,'robust_positive'),(z,a,'spans'),
                               (z,t,None),(b,a,None),(t,t,None)]:
            scores={'3.one.'+s+'-'+k:y for s,y in [('lower',lo),('upper',hi)] for k in r.bounds.CONTROLS}
            for flags in r.consequence(scores,'3.one').values():
                self.assertEqual([k for k,v in flags.items() if v],[] if decision is None else [decision])

    def test_full_window(self):
        galleries=synthetic('window')
        facts=r.report('window',galleries)
        self.assertEqual(facts,json.loads(json.dumps(facts,allow_nan=False)))
        p=facts['panels']['default.score']
        q=prior.report('window',galleries)['panels']['default.score']
        for cell,t in p['eligible'].items():
            for k in ('H','M1','M2','short','discard','widen'):
                self.assertAlmostEqual(t[k],q['eligible'][cell][k])
            self.assertAlmostEqual(t['balanced'],q['eligible'][cell]['b576'])
            self.assertAlmostEqual(t['uniform'],(t['H']+2*q['eligible'][cell]['M'])/3)
            self.assertLessEqual(t['lower'],t['uniform'])
            self.assertEqual(p['charges'][cell]['raw']['uniform']['visual'],2304*238)
        s=p['inference']
        self.assertEqual((s['draws'],s['planned'],s['seed']),(10000,48,261284))
        ids=np.random.default_rng(261284).integers(119,size=(10000,119))
        maximum=np.zeros(len(ids))
        for key,rec in s['scores'].items():
            u=np.asarray(s['totals'][key])
            draw=u[ids].mean(1)
            self.assertAlmostEqual(float(u.mean()),rec['est'])
            self.assertAlmostEqual(float(draw.std(ddof=1)),rec['se'])
            if rec['se']>1.e-12:
                maximum=np.maximum(maximum,np.abs(draw-u.mean())/draw.std(ddof=1))
        self.assertAlmostEqual(float(np.quantile(maximum,.95)),s['critical'])
        self.assertEqual(sum(len(l) for l in p['schedules'].values()),119*6)

    def test_broken_design(self):
        views=synthetic('window')
        views[1]['display']=0
        with self.assertRaises(AssertionError):r.report('window',views)
        with self.assertRaises(ValueError):r.report('none',[])
        with self.assertRaises(AssertionError):r.report('triple',views[1:])


if __name__=='__main__':unittest.main()
