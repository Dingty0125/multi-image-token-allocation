"""Tests with artificial responses. No cached models or benchmark images needed."""
from copy import deepcopy
from random import Random
import unittest

try:
    import numpy as np
    from analysis import geometric as g
    from rerun.geometric import code,answers,verify_level
    from geometric_design import masks,positions
except ModuleNotFoundError as e:
    if e.name!='numpy':raise
    g=None


def toy(size=36,seed=11):
    rand=Random(seed)
    out=[]
    for i in range(8*size):
        group,j=divmod(i,8)
        flags=dict.fromkeys(['first','tie','cap','other','literal_other','invalid'],[0]*24)
        ok=[rand.randrange(2) for _ in range(24)]
        out.append(dict(group=group,prompt=j%4,display=j//4,slot=i%2,annotated=j//4^(j//2%2)^(j%2),
                        score=ok,exact=ok,literal_same=False,same=False,**flags))
    return dict(model='3b',dataset='cord',name='zxceval3',groups=size,columns=g.COLUMNS,examples=out)


@unittest.skipIf(g is None,'analysis requires NumPy')
class Geometry(unittest.TestCase):
    def test_geometry(self):
        for src in ('photo','cord'):
            for smol in (False,True):
                cfg=masks(src,smol)
                n=405 if smol else 384
                a,b=cfg['levels']
                self.assertEqual(a['schedule']['sizes'],[48,84,12])
                self.assertEqual(b['schedule']['sizes'],[192,336,48])
                one,two=cfg['one']
                self.assertEqual(len(one),384)
                self.assertEqual([v+n for v in one],two)
                for x,y in zip(a['ids'],b['ids']):
                    self.assertTrue(set(x)<set(y)<=(set(one)|set(two)))
                if smol:
                    self.assertTrue(set([40+81*i for i in range(5)])<set(a['ids'][2]))
                    self.assertNotEqual(one,list(range(384)))

    def test_schedule(self):
        self.assertEqual(list(positions()),g.COLUMNS[:21])
        levels=masks('cord',True)['levels']
        levels=[dict(outputs=r['schedule']['outputs']) for r in levels]
        q=dict(levels=levels,full=dict(answers=['f']),one=dict(answers=['a','b']))
        values=answers(q)
        self.assertEqual(values[-3:],['f','a','b'])
        for k,v in zip(g.COLUMNS[:21],values):
            step,x,y=v
            t=96 if k.startswith('n1.') else 384
            arm=k.split('.')[1]
            self.assertEqual(x+y,t)
            if arm[0] in 'BC':self.assertEqual(x,y)
            elif arm.endswith('0'):self.assertEqual(x,7*y)
            else:self.assertEqual(y,7*x)
            self.assertEqual(step,0 if arm[0] in 'BM' else 1+int(arm[1]))
        self.assertEqual(values[0],[0,192,192])

    def test_routing(self):
        src=g.validate(toy())
        selected=g.tabulate(src,'slot')
        annotated=g.tabulate(src,'annotated')
        self.assertEqual(selected['cells']['full'],annotated['cells']['full'])
        self.assertEqual(selected['cells']['one']['score'],
                         sum(r['score'][22+i%2] for i,r in enumerate(src['examples'])))
        for direction in ('slot','annotated'):
            values=[]
            for v in src['examples']:
                d=v[direction]
                a,b,c=[v['score'][i+d+1]-v['score'][i+d+3] for i in [0,7,14]]
                values.append([a,c,c-a,b,c-b])
            matrix=np.asarray(values).reshape(36,8,5).mean(1)
            self.assertTrue(np.array_equal(g.contrasts(src,'score',direction),matrix))

    def test_answers(self):
        def pred(s):
            return dict(pred=s,gaps=[2,0],margin=2,capped=False)
        v=code('cord',[{'totals':[x]} for x in ('12.00','12')],1,list(map(pred,['12','12.00','None'])))
        self.assertTrue(v['same'])
        self.assertFalse(v['literal_same'])
        self.assertEqual(v['score'],[1,1,0])
        self.assertEqual(v['literal_other'],[0,1,0])
        self.assertEqual(v['invalid'],[0,0,1])
        self.assertEqual(v['tie'],[1]*3)
        pairs=[dict(label=x,answers=[x]*10) for x in ('TWO','brown')]
        v=code('photo',pairs,0,list(map(pred,['2','two','Brown'])))
        self.assertEqual(v['score'],[1,1,0])
        self.assertEqual(v['exact'],[0,1,0])
        self.assertEqual(v['other'],[0,0,1])

    def test_alignment(self):
        src=g.validate(toy())
        alt={**deepcopy(src),'model':'smol2','name':'zxcevals'}
        base={**deepcopy(src),'name':'kceval3'}
        g.align(base,src,alt)
        alt['examples'][0]['slot']=1
        with self.assertRaises(AssertionError):g.align(base,src,alt)
        src['examples'][10]['annotated']^=1
        with self.assertRaises(AssertionError):g.validate(src)

    def test_interactions_and_constant(self):
        v=[g.contrasts(toy(seed=x),'exact') for x in (16,17,18)]
        m=g.joint(v)
        self.assertTrue(np.array_equal(m[:,15:20],v[1]-v[0]))
        self.assertTrue(np.array_equal(m[:,20:],v[2]-v[1]))
        f=g.assess(m,False)
        self.assertEqual(len(f['scores']),25)
        self.assertEqual(f['seed'],261232)
        d=np.tile(np.array([-1,1,2,-1,2])/8.,(16,5))
        z=g.assess(d)
        self.assertEqual(len(z['descriptive']),25)
        self.assertIsNone(z['sign_flip']['holm']['spatial3.n4'])
        self.assertFalse(z['reversal']['both_priorities'])
        self.assertFalse(z['reversal']['both_spatial_readers'])
        t=np.arange(20)[:,None]%2
        u=(t+1)*np.array([-1,1,2,-1,2])/8.
        z=g.assess(g.joint([u,u,-u]),False)
        self.assertTrue(z['reversal']['both_priorities'])
        self.assertFalse(z['reversal']['both_spatial_readers'])
        self.assertEqual(len(z['descriptive']),5)

    def test_evaluation_mask(self):
        cfg=masks('photo',True)['levels'][1]
        ans=dict(tokens=[2],margin=0,gaps=[0],capped=False,pred='',generated=1)
        entry=dict(kv=3*413*196608,anchors={},outputs=[ans]*7,
                   check=dict(layers=24,verified=48,cut=413,seq=476,hooks=0,steps=1,
                              active=[[192,192]]*2+[[336,48]]*2+[[192,192]]+[[48,336]]*2))
        settings=dict(model='smol2',smoke=False,eos=[2])
        verify_level(entry,settings,cfg,902)
        entry['check']['seq']+=1
        with self.assertRaises(AssertionError):verify_level(entry,settings,cfg,902)


if __name__=='__main__':
    unittest.main()
