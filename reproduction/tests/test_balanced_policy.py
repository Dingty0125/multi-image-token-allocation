"""Enumerate display permutations and free tied outputs, including duplicate questions."""
from itertools import permutations,product
import unittest

try:
    import numpy as np
    from analysis import balanced_policy as p, balanced_inputs as a, balanced_expansion as b
except ModuleNotFoundError as e:
    if e.name!='numpy':raise
    np=None


def oracle(bits,orient):
    n=len(bits)
    menu=a.dp.menu(n)
    start=0 if orient=='ratio' else 2
    result={k:np.zeros((n,len(menu)+4),float) for k in ['share','base','spread','wide','fresh','two','discard','widen','extra']}
    orderings=list(permutations(range(n)))
    step=.5/len(orderings)
    for row in orderings:
        winner=row[0]
        for coin in range(2):
            for t,q in enumerate(row):
                take=lambda v:start+1-int(v)
                col=lambda j:4+menu.index(j)
                assignments={'share':take(bits[winner][1]),'fresh':take(bits[q][1]),
                  'base':col(0),'wide':col(192),'widen':col(192 if t==0 else 0),
                  'spread':col(a.dp.spread(n)[t]),'extra':col(192 if n==1 else 96 if t<2 else 0),
                  'discard':take(bits[q][1]) if not t else col(0),
                  'two':take(bits[q][1] if n==1 else bits[q if t<2 else row[coin]][0])}
                for key,j in assignments.items():result[key][q,j]+=step
    return result


@unittest.skipUnless(np is not None,'requires numpy')
class Study(unittest.TestCase):
    def test_policy(self):
        rng=np.random.default_rng(871)
        for n in range(1,7):
            bits=rng.integers(2,size=(n,2))
            for arm in ('ratio','one'):
                actual=p.probabilities(bits,arm)
                target=oracle(bits,arm)
                self.assertEqual(set(actual),set(target))
                for k,v in target.items():np.testing.assert_allclose(actual[k],v,rtol=0,atol=1.e-12)
        for value in (-1,2,.5):
            with self.assertRaises(AssertionError):p.probabilities([[0,value]],'one')

    def test_fees(self):
        rng=np.random.default_rng(1321)
        for n in a.SIZES:
            u=np.zeros((n,len(a.labels(n)),5))
            control,bounds=p.ceilings(u[:,4:])
            bits=rng.integers(2,size=(n,2))
            for arm in ('ratio','one'):
                z=p.probabilities(bits,arm)
                self.assertTrue(np.all(z['widen'][:,:4]==0))
                out=p.expected_costs(z,bits,[12]*n,[35]*n,np.ones(u.shape[:2]),control)
                for k,v in out.items():
                    mult=0 if k in ('base','P','F') else n if k in ('fresh','wide') else 1
                    self.assertEqual(v['visual'],384*(n+mult))
                    self.assertEqual(v['reader_text'],35*n)
                    self.assertAlmostEqual(v['generated'],n)
                self.assertEqual(out['two']['selector_rows'],min(4,2*n))
                self.assertEqual(out['share']['selector_text'],12)

    def test_label_rows(self):
        col=a.labels(3)
        def row(grade):
            return {'calls':{k:[grade,grade,6,0,int(k=='ratio0'),int(k in ('b384','ratio0')),0,0] for k in col}}
        group=[row(0.),row(1.)]
        z,l=b.boxes([0,1],group,col,'score',False)
        self.assertTrue(np.all(l==6))
        self.assertEqual(z[0].tolist(),[.5,0,1,0,1])
        self.assertEqual(z[col.index('b384')].tolist(),[.5,.5,.5,0,1])
        self.assertTrue(np.all(z[1]==.5))
        group[1]['calls']['ratio0'][2]+=1
        with self.assertRaises(AssertionError):b.boxes([0,1],group,col,'score',False)
        for v in ([0,1,3,0,0,1,1,0],[.5,.5,32,1,1,1,0,0]):a.graded(v)
        for v in ([1,0,3,0,0,0,0,0],[0,0,6,1,0,0,0,0],[0,0,32,0,1,0,0,0]):
            with self.assertRaises(AssertionError):a.graded(v)

    def test_reoptimization_and_net_weights(self):
        bits=np.array([[0,1],[0,0],[1,0]])
        rng=np.random.default_rng(265)
        calls=np.repeat(rng.uniform(size=(3,len(a.labels(3)),1)),5,axis=2)
        archive=np.repeat(rng.uniform(size=(3,4,1)),3,axis=2)
        free=[(0,0),(2,1),(2,4),(0,6)]
        extra=(1,4)
        for idx in free:calls[idx][1:]=[0,1,0,1]
        calls[extra][3:]=[0,1]
        archive[0,2,1:]=[0,1]
        def effect(y,o):
            control,bounds=p.ceilings(y[:,4:])
            return p.evaluate(bits,'ratio',y,o,control,bounds)[2]
        measured=effect(calls,archive)
        for additional in (False,True):
            positions=free+([extra] if additional else [])
            records=[]
            for candidate in product((0,1),repeat=len(positions)+1):
                y=calls.copy()
                y[:]=calls[:,:,:1]
                for idx,v in zip(positions,candidate[:-1],strict=True):y[idx]=v
                o=archive.copy()
                o[0,2,:]=candidate[-1]
                records.append(effect(y,o))
            for k,row in measured.items():
                candidates=[r[k][0] for r in records]
                self.assertAlmostEqual(row[3 if additional else 1],min(candidates),msg=k)
                self.assertAlmostEqual(row[4 if additional else 2],max(candidates),msg=k)

    def test_conditional_draws(self):
        counts=b.draws()
        self.assertEqual(counts.shape,(10000,173))
        rng=np.random.default_rng(b.SEED)
        indices=rng.integers(173,size=(10000,173))
        weights=np.arange(173,dtype=float)/172
        weights[:13]=0.
        mean=weights*weights
        sample=np.zeros((173,len(b.LABELS),5))
        sample[:,0,:]=mean[:,None]
        sample[:,1,:]=weights[:,None]*.4
        res=b.analyze(sample,weights,counts)
        direct=mean[indices].sum(1)/weights[indices].sum(1)
        p0=mean.sum()/weights.sum()
        self.assertAlmostEqual(res['scores'][b.LABELS[0]]['est'],p0)
        self.assertAlmostEqual(res['critical'],np.quantile(abs(direct-p0)/direct.std(ddof=1),.95))
        self.assertEqual(res['varied'],1)
        self.assertEqual(res['planned'],66)
        self.assertNotIn('sim_lo',res['scores'][b.LABELS[1]])
        self.assertEqual(res['scores'][b.LABELS[1]]['direction'],'unresolved')


if __name__=='__main__':unittest.main()
