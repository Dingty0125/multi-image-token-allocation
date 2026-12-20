import unittest
import random
from itertools import product

try:
    import numpy as np
    from analysis import strength as a
    from rerun.strength import indexes,verify_token
    from strength_design import recipe,masks
except ModuleNotFoundError as err:
    if err.name!='numpy':raise
    a=None


def fake(groups=24):
    rng=random.Random(1823)
    out=[]
    for i in range(groups*8):
        v={key:[rng.randrange(2) for _ in range(75)] for key in a.FIELDS}
        v['any_tie']=list(map(max,v['any_tie'],v['tie']))
        drift={name:[0]*21 for name in a.CHECKS}
        display=(i//4)%2
        j=i%4
        out.append(dict(group=i//8,display=display,prompt=j,slot=rng.randrange(2),annotated=display^(j//2)^(j%2),
                        same_total=i//8 in [0,1],drift=drift,**v))
    return dict(groups=groups,examples=out,name='skytrain3',partition='train',dataset='cord',
                columns=a.columns(),overlap=a.overlap())


def direct(r):
    """By output name without the coefficient matrix."""
    def value(e,key,q):
        j=e+'.B' if key=='B' else f"{e}.{key}{q}.{r['slot']}"
        return r['score'][a.columns().index(j)]
    def diff(e,q,p=None):
        return value(e,'M',q)-value(e,'C',p if p else q)
    y=[];z=[]
    for q in (10,12,14,15):
        l,m,h=[diff(e,q) for e in a.LEVELS]
        y.extend([l,h,h-l,m,h-m])
        z.extend([value(e,'O',q)-value(e,'B',q) for e in a.LEVELS])
    for p,q in [(10,12),(12,14),(14,15)]:
        l,h=[diff(e,q)-diff(e,p) for e in ('f1','n4')]
        z.extend([l,h,h-l])
    for q,p in ((12,14),(14,12)):
        l,h=[diff(e,q,p) for e in ('f1','n4')]
        z.extend([l,h,h-l])
    return y,z


@unittest.skipIf(a is None,'Requires NumPy')
class StrengthTests(unittest.TestCase):
    def test_indices(self):
        ix,old=indexes()
        self.assertEqual([len(set(z)) for z in [ix,old]],[75,21])
        for term,(h,j) in zip(a.columns(),ix):
            k=[96,384][h]
            cfg=recipe(k)
            i,x,y=cfg['actions'][j]
            s=cfg['counts'][i]
            t=384 if term.startswith('f') else k
            self.assertEqual(x+y,t)
            arm=term[3]
            d=0 if arm=='B' else int(term[-1])
            q=8 if arm=='B' else int(term[4:6])
            self.assertEqual([x,y][d],t*(8 if arm in 'BC' else q)//16)
            self.assertEqual([s,k-s][d],k*(8 if arm in 'BM' else q)//16)
            self.assertEqual(j in cfg['anchors'],s==x and k-s==y)
        priority=[list(range(384)),[1]*384]
        low,high=[masks(priority,k) for k in [96,384]]
        for row,z in zip(low,high):
            self.assertLess(set(row),set(z))
            n=sum(x<384 for x in row)
            self.assertEqual(row,list(range(384-n,384+(96-n))))

    def test_all_contrasts(self):
        src=fake(8)
        mat=a.subset(src,'score')
        ref=[direct(x) for x in src['examples']]
        for j,plan in enumerate(a.families()[1:]):
            m=mat@np.stack(list(plan.values()),axis=1)
            np.testing.assert_array_equal(m,[r[j] for r in ref])
            out=a.assess(src,'score',j,False)
            self.assertEqual([z['net_count'] for z in out['scores'].values()],list(m.sum(0)))

    def test_bounds(self):
        cols=[a.families()[j] for j in (1,2)]
        coeff=np.stack([v for z in cols for v in z.values()],axis=1)
        x=a.subset(fake(1),'score')[:1]
        flags=np.zeros_like(x,bool)
        ids=[0,1,4,5,20,31,32]
        flags[:,ids]=True
        b=a.ranges(x,flags,coeff)
        values=[]
        for trial in product([0,1],repeat=len(ids)):
            x[:,ids]=trial
            values.append((x@coeff)[0])
        np.testing.assert_array_equal(b[:,0],np.min(values,0))
        np.testing.assert_array_equal(b[:,1],np.max(values,0))

    def test_degenerate_and_previous(self):
        src=fake(4)
        for r in src['examples']:
            r['score']=[0]*75
            r['drift']['score'][0]=r['drift']['string'][0]=1
        out=a.assess(src,'score',False,False)
        self.assertFalse(out['joint'])
        self.assertTrue(all('sim_hi' not in z for z in out['scores'].values()))
        change=a.summary(src,'score')['new_minus_old']
        self.assertEqual(change['f1']['B'],-1)
        self.assertEqual(change['f1']['G'],1)
        self.assertEqual(change['n4']['G'],0)

    def test_unrounded_joint(self):
        src=fake(24)
        for v in src['examples']:
            v['score']=[int((k.startswith('n4.M') or k.startswith('f1.C')) and v['group']!=0) for k in a.columns()]
        self.assertTrue(a.assess(src,'score',False,False)['joint'])
        self.assertTrue(a.assess(src,'score',True,False)['relax_either'])
        for v in src['examples']:
            v['score'][a.columns().index('n4.M12.'+str(v['slot']))]=0
        out=a.assess(src,'score',False,False)
        self.assertTrue(out['reversal']['7:1']['fixed'])
        self.assertFalse(out['joint'])

    def test_schema_and_end(self):
        src=fake(186)
        a.validate(src)
        src['examples'][7]['group']=1
        with self.assertRaises(AssertionError):a.validate(src)
        r=dict(pred='x',tokens=[1,2],generated=2,gaps=[.5,.1],capped=False,margin=.5)
        verify_token(r,[2])
        with self.assertRaises(AssertionError):verify_token(r,[1,2])
        with self.assertRaises(AssertionError):verify_token(r,[1])

    def test_pair_flips(self):
        x=np.array([[1,1],[1,-1],[-1,1],[1,1],[1,1],[1,1]])
        x[:,1]=0
        y=a.flip(x,['a','b'],508,20000)
        self.assertEqual(y['p']['b'],1.)
        self.assertAlmostEqual(y['p']['a'],14/64,delta=.02)
        self.assertAlmostEqual(y['holm']['a'],2*y['p']['a'])
        self.assertEqual(y,a.flip(x,['a','b'],508,20000))
