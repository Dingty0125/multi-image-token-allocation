"""Independent permutation, replacement, charge and interval checks."""
import itertools
import unittest

try:
    import numpy as np
    from analysis import bundle_policy as g, bundle_share as b
except ModuleNotFoundError as err:
    if err.name!='numpy':raise
    np=None


def actions(order,x,coin):
    n=len(order)
    a,c=order[0],order[1] if n>1 else order[0]
    all0=[0]*n
    hard=lambda j:3-x[j,1]
    cheap=lambda j:3-x[j,0]
    yield 'share',[hard(a)]*n
    d=all0.copy()
    d[a]=hard(a)
    yield 'discard',d
    w=all0.copy()
    w[a]=1
    yield 'widen',w
    if n>1:
        y=[cheap(order[coin])]*n
        y[a],y[c]=cheap(a),cheap(c)
        yield 'two',y
    else:yield 'two',[hard(a)]
    yield 'base',all0
    yield 'fresh',[hard(j) for j in range(n)]
    yield 'wide',[1]*n
    for name,t in (('split',4),('single',5)):
        y=all0.copy()
        y[a]=y[c]=t if n>=2 else 1
        yield name,y


def exhaustive(grade):
    n=len(grade)
    better={}
    for k in (1,2):
        options=itertools.combinations(range(n),min(k,n))
        better['J'+str(k)]=max(sum(1 if i in subset else x for i,x in enumerate(grade))/n for subset in options)
    return better


@unittest.skipIf(np is None,'Requires NumPy')
class BundleTests(unittest.TestCase):
    def test_all_orders(self):
        for n in range(1,6):
            for a in itertools.product((0,1),repeat=n):
                bits=np.array(list(zip(a,a[::-1])))
                rates=g.mix(bits,'3')
                hist={k:np.zeros_like(v) for k,v in rates.items()}
                total=0
                for order in itertools.permutations(range(n)):
                    for coin in (0,1):
                        for k,choices in actions(order,bits,coin):
                            hist[k][np.arange(n),choices]+=1
                        total+=1
                for k,obs in hist.items():np.testing.assert_allclose(rates[k],obs/total,atol=1e-14,rtol=0)

    def test_replacements(self):
        rng=np.random.default_rng(481)
        for n in range(1,18):
            v=rng.random((n,3))
            v=np.sort(v,axis=1)[:,[1,0,2]]
            for k in (1,2):
                y=g.replace(v,k)
                np.testing.assert_allclose(y,[exhaustive(a)['J'+str(k)] for a in v.T])
            np.testing.assert_allclose(g.replace(v,0),v.mean(0))
            np.testing.assert_allclose(g.replace(v,n),1)
        with self.assertRaises(AssertionError):g.replace(v,-1)

    def test_uncertain(self):
        rng=np.random.default_rng(881)
        for n in (1,2,5):
            bits=rng.integers(2,size=(n,2))
            bank=rng.random((n,6))
            idx=list(np.ndindex(bank.shape))
            change=[idx[i] for i in rng.choice(len(idx),6,replace=False)]
            intervals=b.values(bank)
            for i in change:intervals[i][1:]=[0,1]
            v,limits=g.evaluate(bits,'3',intervals)
            observed=[]
            for values in itertools.product((0,1),repeat=6):
                x=bank.copy()
                for i,a in zip(change,values):x[i]=a
                y={k:(p*x).sum()/n for k,p in g.mix(bits,'3').items()}
                y.update(exhaustive(x[:,0]))
                observed.append([y['share']-y[k] for k in limits])
            obs=np.array(observed)
            a=np.stack(list(limits.values()))
            np.testing.assert_allclose(obs.min(0),a[:,1],atol=1.e-12)
            np.testing.assert_allclose(obs.max(0),a[:,2],atol=1.e-12)
            np.testing.assert_allclose([v['share']-v[k] for k in limits],a[:,0],atol=1.e-12)

    def test_money(self):
        for n in (1,2,3,4,18):
            text=[50+2*j for j in range(n)]
            row=g.costs(text)
            for k in ('share','discard','widen','two','extra'):
                self.assertEqual(row[k]['visual'],(n+1)*384)
            self.assertEqual(row['two']['selector_text'],min(n,2)*sum(text)/n)
            self.assertEqual(row['fresh']['selector_text'],sum(text))
            for v in row.values():self.assertEqual(v['calls']*2,v['selector_rows'])

    def test_same_choice(self):
        for m in '37s':
            bits=np.ones((4,2),int)
            y=g.mix(bits,m)
            self.assertEqual(set(y),set(g.rules(m)).difference({'J1','J2'})|{'share'})
            for key in ('share','two','fresh'):np.testing.assert_array_equal(y[key][:,2],1)
            grades=np.full((4,6,3),.5)
            grades[:,2,1:]=[0,1]
            vals,gaps=g.evaluate(bits,m,grades)
            for key in ('fresh','two'):np.testing.assert_allclose(gaps[key],0)
            self.assertEqual(vals['J1'],.625)
            self.assertEqual(vals['J2'],.75)

    def test_check_maps(self):
        self.assertEqual(len(b.LABELS),54)
        self.assertEqual(sum(k.endswith('.single') for k in b.LABELS),2)
        self.assertEqual(sum(k.endswith('.split') for k in b.LABELS),4)
        fixture=[{k:dict(score=.8,exact=0,tie=int(k.startswith('7.')),cap=0) for k in b.src.PATHS}]
        xs=b.extra(fixture,'score')
        np.testing.assert_allclose(xs[0,1],[.8,0,1])
        np.testing.assert_allclose(xs[0,2],[.8,.8,.8])

    def test_aggregate(self):
        ng=173
        rng=np.random.default_rng(872)
        w=rng.integers(0,5,ng)/4
        z=rng.normal(size=(ng,54))*w[:,None]
        z[:,0]=w*.5
        c=b.draws()
        q=b.analyze(b.values(z),w,c)
        expected=z.sum(0)/w.sum()
        sims=np.array([(a[:,None]*z).sum(0)/(w*a).sum() for a in c])
        sd=sims.std(0,ddof=1)
        np.testing.assert_allclose([s['est'] for s in q['scores'].values()],expected)
        t=np.max(np.abs(sims[:,1:]-expected[1:])/sd[1:],axis=1)
        self.assertAlmostEqual(q['critical'],np.quantile(t,.95))
        self.assertEqual(q['varied'],53)
        self.assertEqual(q['scores'][b.LABELS[0]]['direction'],'unresolved')
        self.assertNotIn('sim_lo',q['scores'][b.LABELS[0]])

    def test_invalid(self):
        for data in ([[0,2]],[[1],[0]],[[0,.01]],[]):
            with self.assertRaises(AssertionError):g.mix(data,'3')
        with self.assertRaises(AssertionError):g.costs([5])
        with self.assertRaises(AssertionError):g.mix([[1,1]],'x')


if __name__=='__main__':
    unittest.main()
