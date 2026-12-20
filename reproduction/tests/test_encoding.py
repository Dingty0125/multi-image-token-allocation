"""CPU checks for the registered encoding family, archived fields and rerun dependencies."""
import unittest
from rerun.jobs import plan
try:
    import numpy as np
    from rerun.encoding import compare_row
    from analysis import encoding as a
except ModuleNotFoundError:
    np=None


@unittest.skipIf(np is None,'requires NumPy')
class EncodingTests(unittest.TestCase):
    def test_dependencies(self):
        tasks=plan(['eztrain3','eztrain7'])
        keys=[x.key for x in tasks]
        self.assertNotIn('zxcsm3',keys)
        self.assertLess(keys.index('ezsm3'),keys.index('zxtrain3'))
        self.assertLess(keys.index('zxtrain3'),keys.index('eztrain3'))
        self.assertLess(keys.index('ezsm7'),keys.index('eztrain7'))
        for m in '37':
            k=keys.index('ezsm'+m)
            self.assertEqual(tasks[k].program,'encoding_run')
            self.assertIn('--smoke',tasks[k].options)
            self.assertIn('rksm'+m,tasks[k].requires)
            self.assertIn('rktrain3',tasks[keys.index('eztrain'+m)].requires)

    def test_decisions(self):
        scores={}
        for name in a.FAMILY:
            x=-.2 if name.split('.')[-1] in ('n1','f1') else .2
            scores[name]=dict(sim_hi=x+.1,sim_lo=x-.1)
        self.assertTrue(a.decisions(scores)['spatial3']['fixed']['both'])
        scores['spatial3.joint.f1']['sim_hi']=0.
        out=a.decisions(scores)
        self.assertFalse(out['spatial3']['fixed']['both'])
        self.assertTrue(out['spatial3']['fixed']['separate'])
        self.assertTrue(out['spatial3']['native']['both'])
        del scores['saliency3.separate.n4']['sim_lo']
        self.assertFalse(a.decisions(scores)['saliency3']['native']['both'])

    def test_historical(self):
        base=dict(pred='122',generated=2,capped=False,margin=0.125)
        b=dict(base,tokens=[1,2])
        later=dict(b,pred='123',tokens=[2,2])
        z=compare_row([base,b],[later,later],{'totals':['123']})
        self.assertEqual(z['text'],[1,1])
        self.assertEqual(z['grade'],[1,1])
        self.assertEqual(z['sequence'],[None,1])
        self.assertEqual(z['first_token'],[None,1])

    def test_matrix(self):
        def entries(pattern):
            out=[]
            for i in range(16):
                v=[0]*24
                for j,k in enumerate([0,14,7]):
                    d=pattern[j]
                    if d:v[k+(1 if d>0 else 3)+i%2]=1
                out.append(dict(score=v,exact=v))
            return out
        def data(key):
            rows=[]
            separate=entries([-1,1,1])
            both=entries([0,1,-1])
            for i in range(16):
                vals=dict(separate=separate[i],joint=both[i])
                rows.append(dict(group=i//8,display=i//4%2,prompt=i%4,slot=i%2,annotated=i%2,
                                 results=dict(saliency=vals,spatial=vals)))
            return dict(name=key,groups=2,examples=rows)
        records=list(map(data,a.NAMES))
        mat=a.matrix(records,'score')
        self.assertEqual(mat.shape,(2,45))
        np.testing.assert_equal(mat[0,:15],[-1,1,2,1,0,0,1,1,-1,2,1,0,-1,-2,2])
        res=a.assess(mat,permutations=False)
        self.assertIsNone(res['critical'])
        self.assertEqual(len(res['descriptive']),45)
        records[1]['examples'][0]['slot']=1
        with self.assertRaises(AssertionError):a.matrix(records,'score')

    def test_statistic(self):
        mat=np.random.default_rng(29).integers(-8,9,size=(16,45))/8
        mat[:,0]=0
        out=a.assess(mat,permutations=False)
        self.assertEqual(out['descriptive'],[a.FAMILY[0]])
        g=np.random.default_rng(261245)
        raw=mat[g.integers(16,size=(10000,16))].mean(1)
        se=raw[:,1:].std(0,ddof=1)
        maximum=np.max(np.abs((raw[:,1:]-mat[:,1:].mean(0))/se),axis=1)
        self.assertAlmostEqual(float(np.quantile(maximum,.95)),out['critical'])
        for j,key in enumerate(a.FAMILY[1:],1):
            self.assertAlmostEqual(out['scores'][key]['est'],mat[:,j].mean())


if __name__=='__main__':unittest.main()

