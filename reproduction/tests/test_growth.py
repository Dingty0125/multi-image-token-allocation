"""Test the receipt expansion with artificial decodes and independent algebraic checks."""
from random import Random
from itertools import product
import unittest
try:
    import numpy as np
    from analysis import growth as a
    from rerun.growth import columns,fields
    from growth_design import designs,masks,setting,access_plan
except ModuleNotFoundError as e:
    if e.name!='numpy':raise
    a=None


def fake(groups=186,seed=443):
    rng=Random(seed)
    rows=[]
    for i in range(groups*8):
        same=i//8 in (1,3)
        z=[rng.randrange(4) for _ in range(36)]
        slot=rng.randrange(2)
        mark=[int(t==0) for t in z]
        other=mark if same else [int(t==1) for t in z]
        f,j=divmod(i%8,4)
        zero=[0]*36
        rows.append(dict(slot=slot,score=mark,exact=mark,other=other,literal_other=other,
                         group=i//8,display=f,prompt=j,annotated=f^(j//2)^(j%2),
                         old_flag=[0]*14,cap=zero[:],first=zero[:],later=zero[:],invalid=zero[:],
                         same_total=same,literal_same=same,
                         drift={k:[0]*14 for k in ['text','length','score','exact','other','literal_other']},
                         open_drift={k:[0]*4 for k in ['tokens','length','text','score','exact','other','literal_other']}))
    return dict(dataset='cord',partition='train',groups=groups,name='growtrain3',
                columns=a.COLUMNS,anchors=a.ANCHORS,examples=rows)


@unittest.skipIf(a is None,'analysis requires NumPy')
class Expansion(unittest.TestCase):
    def test_masks(self):
        loc,prev=columns()
        cfg=designs()
        self.assertEqual(len(set(loc)),28)
        self.assertEqual(len(set(prev)),14)
        for arm,level,d in product('BMCO',a.STATES,range(2)):
            z=loc[a.POS[a.key(level,d,arm)]]
            v=cfg[z[0]]
            row,x,y=v['actions'][z[1]]
            first=v['first'][row]
            self.assertEqual(([first,v['k']-first],[x,y]),setting(arm,level,d))
        w=[list(range(384)),[1]*384]
        p=access_plan(w)
        for i,entry in enumerate(p):
            self.assertEqual(entry['name'],a.SUPPLEMENT[i])
            keep=masks(w,384)[1+i//4]
            self.assertEqual(len(keep),384)
            self.assertEqual(len(set(keep)-set(entry['ids'])),0 if i%2 else 36)
        self.assertEqual(set(p[0]['ids'])-set(range(384)),set(range(384,396)))
        self.assertEqual(set(p[4]['ids'])&set(range(384)),set(range(372,384)))

    def test_response_flags(self):
        def make(v):return dict(pred=str(v),tokens=[v,2],generated=2,gaps=[1,0],capped=False,margin=1)
        rows=[make(1)]*36
        rows[29]=dict(make(2),generated=3,tokens=[1,2,3],gaps=[2,1,0])
        y=fields([{'totals':['1.00']},{'totals':['2.00']}],0,rows,[make(2)]*14)
        self.assertEqual(sum(y['score']),35)
        self.assertEqual(sum(y['exact']),0)
        self.assertEqual(sum(y['drift']['score']),14)
        self.assertEqual(y['open_drift']['tokens'],[1,0,0,0])
        self.assertEqual(y['open_drift']['length'],[1,0,0,0])
        self.assertEqual(sum(y['later']),36)
        self.assertEqual(sum(y['first']),0)

    def test_aggregate(self):
        scores={k:dict(sim_lo=-1.,sim_hi=1.) for k in a.FAMILY}
        for k in ('D.s','D.s-r'):scores[k]['sim_lo']=.1
        self.assertTrue(a.verdict(scores)['larger_selected_contribution'])
        self.assertFalse(a.verdict(scores)['supported_increase_via_selected'])
        scores['D.h']['sim_lo']=.1
        self.assertTrue(a.verdict(scores)['supported_increase_via_selected'])

    def test_accounting(self):
        for z in product((0,1),repeat=4):
            t=a.increments(z)
            self.assertEqual(t['h'],t['s']+t['r'])
            self.assertEqual(t['s']-t['r'],z[1]-z[2])
            self.assertEqual(t['rH']-t['rL'],t['i'])
        g=a.validate(fake())
        v,ok=a.matrix(g,'score')
        self.assertEqual(ok.sum(),184)
        z=a.sensitivity(g,'score')
        for name,net in zip(a.FAMILY,8*v.sum(0)):
            self.assertEqual(z[name]['net'],net)
            self.assertEqual(z[name]['lower'],net)
            self.assertEqual(z[name]['upper'],net)
        self.assertEqual(a.key('HL',1,'B'),a.key('LH',0,'B'))

    def test_inference(self):
        z=fake(20)
        x,ok=a.matrix(z,'score')
        dist=a.resample(x,ok,23)
        ids=np.random.default_rng(261234).integers(20,size=(23,20))
        for row,pick in zip(dist,ids):
            self.assertTrue(np.array_equal(row,a.mean(x[pick],ok[pick])))
        p=a.symmetric(x,np.zeros(46,dtype=bool),123)
        signs=np.random.default_rng(261235).integers(2,size=(123,20))*2-1
        expected=((abs(signs@x)>=abs(x.sum(0))).sum(0)+1)/124
        self.assertEqual(list(p['raw'].values()),expected.tolist())
        q=a.report(z,False)
        self.assertEqual(len(q['score']['scores']),46)
        self.assertEqual(len(q['score']['access']['scores']),8)
        self.assertEqual(len(q['score']['equal_addition']['scores']),6)

    def test_bounds(self):
        src=fake(6)
        r=src['examples'][0]
        def idx(stage):return a.POS[a.key(stage,r['slot'],'C')]
        r['later'][idx('HL')]=1
        r['drift']['score'][a.ANCHORS.index(a.key('HH',r['slot'],'C'))]=1
        z=a.sensitivity(src,'score')
        key='C.rH'
        self.assertEqual(z[key]['upper']-z[key]['lower'],2)
        possibilities=[]
        for v,w in product((0,1),repeat=2):
            r['score'][idx('HL')]=v
            r['score'][idx('HH')]=w
            m,_=a.matrix(src,'score')
            possibilities.append(m[:,a.FAMILY.index(key)].sum()*8)
        self.assertEqual(min(possibilities),z[key]['lower'])
        self.assertEqual(max(possibilities),z[key]['upper'])

    def test_transitions_and_null(self):
        rows=fake(7)['examples']
        v=a.tabulate(rows,'score')
        for a0 in 'CO':
            self.assertEqual(sum(v['HL_to_HH'][a0+'.'+x+'-'+y] for x,y in
                                 product(('correct','rival','neither'),repeat=2)),40)
        z=fake(7)
        for r in z['examples']:
            for k in ('score','other','exact','literal_other'):r[k]=[0]*36
        out=a.report(z)
        self.assertEqual(len(out['score']['descriptive']),46)
        self.assertFalse(any(out['score']['verdict'].values()))
        self.assertIsNone(out['score']['flip']['holm']['D.s-r'])


if __name__=='__main__':unittest.main()
