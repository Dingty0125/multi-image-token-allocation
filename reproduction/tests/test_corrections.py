from copy import deepcopy
import unittest
from random import Random

try:
    import numpy as np
    from analysis import corrections as a
    from rerun.corrections import weights,family,metadata
except ModuleNotFoundError as e:
    if e.name not in ('numpy','PIL'):raise
    a=None


def demo(key):
    r=Random(124)
    data,n,h=a.COHORTS[key[2]]
    out=dict(columns=list(a.LABELS),groups=n,examples=[],name=key,dataset=data)
    chart=data=='charts'
    for i in range(n*2*h):
        g,x=divmod(i,h*2)
        order,j=divmod(x,h)
        t=j^order if chart else (j//2)^(j%2)^order
        share=([.75,.25][t])
        score=[r.randrange(2) for _ in range(10)]
        other=[(1-v)*r.randrange(2) for v in score]
        val=dict(group=g,display=order,request=j,slot=None if chart else j%2,annotated=t,
                 exact=score,cap=[0]*10,tie=[0]*10,score=score,counts=[216,72],n=288 if chart else 384,
                 other=other,cross=.6,cross_fraction=.5,drift={k:[0,0] for k in ('string','score','exact')},
                 share=[share,.5,share,.5,.6,share,.5,.4,share,.5])
        out['examples'].append(val)
    return out


@unittest.skipIf(a is None,'analysis requires NumPy')
class Corrections(unittest.TestCase):
    def test_formulas(self):
        ids=[0,2,3,4]
        trace={'S':[[3,.2],[0,.9],[0,-.5],[1,.5]],'L':[[0,.6],[3,.9],[3,-.1],[3,.3]]}
        v=weights(4,ids,trace)
        z=metadata(4,ids,v,trace)
        self.assertEqual(z['cross'],4)
        self.assertAlmostEqual(z['sent'],1.6)
        self.assertTrue(np.allclose(v['S'],8*np.array([1.9,1.5,1.,1.2])/5.6))
        self.assertTrue(np.allclose(v['G'],[2]*4))
        self.assertTrue(np.allclose(v['P'],[4/3]*3+[4]))
        self.assertTrue(np.allclose(v['O'],[1]*4))
        self.assertTrue(np.allclose(v['C'],[2/3]*3+[2]))
        for name,share in [('SQ',[6,2]),('SP',[4,4]),('LQ',[6,2]),('LP',[4,4])]:
            self.assertTrue(np.allclose(z['mass'][name],share))
        with self.assertRaises(AssertionError):weights(4,ids,{**trace,'L':trace['S']})
        with self.assertRaises(AssertionError):weights(4,[0,1,2,3],trace)

    def test_means(self):
        for name in ('u2ceval3','u2qtest7'):
            src=a.validate(demo(name))
            z=a.matrix(src)
            chart=src['dataset']=='charts'
            self.assertEqual(a.family(chart),family(src['dataset']))
            g=[r for r in src['examples'] if r['group']==9]
            if chart:
                signed=sum(r['score'][0]*(2*r['annotated']-1) for r in g)/2
                self.assertEqual(signed,z['gap.O'][9])
                self.assertTrue(np.array_equal(z['gap.P'],z['second.P']-z['first.P']))
            else:
                gap=sum(r['score'][8]-r['other'][8] for r in g)/8
                self.assertEqual(gap,z['margin.LQ'][9])
                for k in a.family(False):
                    h,left=k.split('.')
                    w,t=left.split('-')
                    self.assertTrue(np.array_equal(z[k],z[h+'.'+w]-z[h+'.'+t]))

    def test_intervals(self):
        out=demo('u2ceval7')
        r=a.report(out)
        self.assertEqual(len(r['scores']),24)
        self.assertEqual(r['seed'],261216)
        self.assertEqual(r['drift']['comparisons'],576)
        for k,v in r['scores'].items():
            self.assertLess(v['sim_lo'],r['means'][k])
            self.assertGreater(v['sim_hi'],r['means'][k])
            self.assertLessEqual(r['paired_sign'][k]['flip'],r['paired_sign'][k]['flip_holm'])

    def test_invalid(self):
        out=a.validate(demo('u2ceval7'))
        for k,v in [('slot',None),('share',[.5]*10),('counts',[2,1]),('annotated',1)]:
            b=deepcopy(out)
            b['examples'][0][k]=v
            with self.assertRaises(AssertionError):a.validate(b)


if __name__=='__main__':unittest.main()
