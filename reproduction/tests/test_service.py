from copy import deepcopy
from random import Random
import unittest
try:
    import numpy as np
    from analysis import service as a
    from rerun.service import positions,layer_profile,ideal,dims,planned_caches
    from block_cost_design import shape
except ModuleNotFoundError as e:
    if e.name not in ('numpy','PIL'):raise
    a=None


def timings(g=10):
    r=Random(g)
    def delay():return 10+12*r.random()
    x={'prepare.ms':delay()}
    for k in a.COLD:
        s='cold.'+k+'.'
        x.update({s+'first':delay(),s+'base':1000,s+'peak':2000,s+'extra':1000,s+'ms':35+delay()})
    for name in a.CONTROL:
        p='build.'+name+'.'
        n=len(planned_caches(name))
        size=n*306*36864
        x.update({p+'ms':delay(),p+'states':n,p+'kv':size,p+'storage':size+10,p+'payload':size+6,
                  p+'encoded_prefix_positions':306*n})
        for k in ('one','two'):
            x[k+'.'+name+'.ms']=30+delay()
            x[k+'.'+name+'.first']=delay()
        w=sum(x[k] for k in ('prepare.ms',p+'ms','one.'+name+'.ms','two.'+name+'.ms'))
        x['two_saved.'+name+'.ms']=w
        v=x['cold.'+name+'.ms']+delay()+30
        x['cold_plus_rebuild.'+name+'.ms']=v
        x['twocall_delta.'+name+'.ms']=w-v
        for term in ('ms','first'):
            x['rebuild_minus_saved.'+name+'.'+term]=delay()-delay()
    return x


@unittest.skipIf(a is None,'analysis requires NumPy')
class ResourceStudy(unittest.TestCase):
    def test_development(self):
        z=dict(name='lhdev3',groups=16,dataset='photo',split='dev',model='3b',repetitions=2,audit={},
               examples=[[timings(2*i+j) for j in (0,1)] for i in range(16)])
        r=a.report(a.validate(z))
        self.assertEqual(len(r['simultaneous']),86)
        s=r['scores']
        self.assertAlmostEqual(s['cold.O-M.first']['est'],s['cold.O.first']['est']-s['cold.M.first']['est'])
        self.assertAlmostEqual(s['two_saved.E-M.ms']['est'],s['two_saved.E.ms']['est']-s['two_saved.M.ms']['est'])
        bad=deepcopy(z)
        bad['examples'][5][1]['build.E.states']=1
        with self.assertRaises(AssertionError):a.validate(bad)
        z['examples'][1][0]['cold.M.first']=-.1
        with self.assertRaises(AssertionError):a.validate(z)

    def test_layer_counts(self):
        n=384
        for depth,unit in [(36,1024),(28,2048)]:
            for tag in a.CUT:
                full=815
                histories=shape(tag,n,full,depth)
                totals=positions(tag,n,full,depth)
                details=dict(original=144,q=144)
                if tag=='O':details['weight']=144
                if tag=='C':details['weight']=192
                if tag=='S':details.update(weight=180,other=216)
                item=dict(method=tag,peak=5000,base=2000,wall=.5,answer='7'*64,units=totals,
                          history=[[[i,.2] for i in r] for r in histories],details=details if tag!='Dense' else {})
                ans,v=layer_profile(item,full,n,depth,unit)
                self.assertEqual(v.shape,(2,depth))
                self.assertEqual(ans['decode_positions'],depth*3)
                self.assertEqual(ans['kv_bytes'],unit*(full*depth-(0 if tag=='Dense' else (depth-2)*n)))
                self.assertEqual(ans['prefill_positions'],sum(sum(x) for x in histories)-3*depth)
                item['history'][-1][0][0]+=1
                with self.assertRaises(AssertionError):layer_profile(item,full,n,depth,unit)

    def test_totals(self):
        d=dims('photo',16,24,2)
        self.assertEqual(ideal('dense',d),[768,0])
        self.assertEqual(ideal('M',d),[288,96])
        self.assertEqual(ideal('equal',d),[384,0])
        self.assertEqual(ideal('B',d),[288,0])
        q=dims('mp',32,24,4)
        self.assertEqual(sum(ideal('M',q)),q['total'])
        self.assertEqual(ideal('B',q),ideal('M',q))


if __name__=='__main__':unittest.main()
