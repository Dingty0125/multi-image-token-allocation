"""Artificial displays test location selection, crossed calls and uncertainty cancellations."""
from copy import deepcopy
from itertools import product
from math import isclose
import unittest

try:
    import numpy as np
    from analysis import location_policy as p, location_inputs as data, location_results as stats
    from rerun import locations as raw, location_checks as check
    from rerun.jobs import plan,registry
    import place_design as d
    from test_arrival_layout import vision,packed,hx
except ModuleNotFoundError as error:
    if error.name!='numpy':raise
    np=None


def surface(j):
    """Deliberately duplicate rank lists intermittently. Always use nested cuts."""
    scores=[]
    for k in range(4):
        shift=51*(k if j%7 else k//2)+j%31+1
        scores.append(dict(scores=np.roll(np.arange(768),shift).tolist()*2))
    masks=d.bank([[1.]*768]*2,scores,False)
    return {k:data.bits(v) for k,v in masks.items()}


def fixture(g,m):
    j=g['gallery']
    masks=surface(j)
    entries=[]
    prior=[q['readers'][m] for q in g['questions']]
    for i,r in enumerate(prior):
        made={}
        for q,key in enumerate(p.COLUMNS):
            v=(391*j+19*i+157*int(m)+17*q)
            grade=(0.,0.,.7,.5,1.,1.,.875)[v%7]
            stop=int(v%97==3)
            tie=int(v%53==0)
            row=[grade,grade,32 if stop else v%32+1,stop,tie,int(tie or v%43==1),0,0]
            if key in p.SIZES:row=r['calls'][key][0][:]
            made.setdefault(masks[key],row)
        grades={k:made[z] for k,z in masks.items()}
        ids=raw.index([masks[k] for k in p.COLUMNS])
        entries.append(dict(reader_text=r['reader_text'],calls=grades,strings=dict(zip(p.COLUMNS,ids,strict=True))))
    row=dict(masks=masks,records=entries,users=[0,1,2,3],sets=[0,1,2,3])
    return row,prior


def sample():
    from test_arrival_stats import synthetic
    display=synthetic('window')[0]
    row,prior=fixture(display,'3')
    return display,row,prior


@unittest.skipIf(np is None,'needs NumPy')
class Locations(unittest.TestCase):
    def test_programs(self):
        self.assertEqual(set(raw.KEYS),{k for k,t in registry().items() if t.program=='place_run'})
        for key in raw.KEYS:
            tasks=plan([key])
            task=tasks[-1]
            self.assertEqual(key,task.key)
            self.assertIn('arw'+key[2:],task.requires)
            self.assertEqual(task.blocks,119 if key in raw.EVAL else 1)
            self.assertEqual(task.options[task.options.index('--model')+1],key[-1]+'b')
            self.assertEqual(task.options[task.options.index('--source')+1],'arw'+key[2:])
            if key in raw.EVAL:self.assertLessEqual(set(raw.DEV),set(task.requires))

    def test_score(self):
        rng=np.random.default_rng(668)
        x=rng.normal(size=(1536,47)).astype('f')
        w=rng.normal(size=(8,47)).astype('f')
        z=d.priority(x,w)
        self.assertEqual(z,d.priority(x,w[[1,0,2,4,3,7,5,6,6,7]]))
        y=d.priority(np.roll(x,768,axis=0),w)
        np.testing.assert_array_equal(y['raw'],np.roll(z['raw'],768,axis=1))
        z['fp64']=d.audit64(x,w,z)
        order,error,f=check.verify_rank(z,True)
        self.assertEqual(f['member'],0)
        self.assertEqual(f['swaps'],0)
        self.assertLess(f['max_raw'],.0001)
        self.assertLess(f['max_score'],.001)
        self.assertLess(error,1e-5)
        for key in ('scores','member','counts','boundaries','raw'):
            bad=deepcopy(z)
            if key=='scores':bad[key][0]=0.
            if key=='member':bad[key][0]=(bad[key][0]+1)%16
            if key=='counts':bad[key][0][0]+=1
            if key=='boundaries':bad[key][1]['336']+=1
            if key=='raw':bad[key][0][1]=-2.
            with self.assertRaises(AssertionError):check.verify_rank(bad,True)
        with self.assertRaises(AssertionError):d.priority(x,np.zeros_like(w))

    def test_position_and_membership_ties(self):
        x=np.ones((1536,4),dtype=np.float32)
        z=d.priority(x,x[:1])
        self.assertEqual(z['counts'],[[768]+[0]*15]*2)
        self.assertEqual(z['scores'],[0.]*1536)
        z['fp64']=d.audit64(x,x[:1],z)
        meta=vision(2)
        mask=d.bank(meta['weights'],[z]*4,True)
        out=dict(metadata=meta,rankings=[z]*4,mask=mask)
        bank,err,logs=check.verify_masks(out,True)
        self.assertEqual(len(logs),4)
        self.assertTrue(all(t['swaps']==0 for t in logs))
        self.assertEqual(err,0.)
        r=packed(2,False,meta,bank)
        self.assertGreater(check.base.positions(r,meta,2,False,bank),0)
        self.assertEqual(bank['r3.ratio0'],list(range(336))+list(range(768,816)))
        r['shapes']['r2.ratio1']['prefix']=hx(6)
        with self.assertRaises(AssertionError):check.base.positions(r,meta,2,False,bank)
        out['mask']['r2.ratio0']=bank['r2.ratio1']
        with self.assertRaises(AssertionError):check.verify_masks(out,True)

    def test_signals_and_aliases(self):
        g,row,prior=sample()
        counters=data.verify_display(row,prior)
        self.assertEqual((counters['calls'],counters['anchors'],counters['unique_masks']),(60,12,9))
        outcome,charges=stats.view(g,row)
        for met,x in outcome.items():
            s=x['moved']
            self.assertEqual(s['E']['mask'],8)
            self.assertEqual(s['00']['mask'],0)
            self.assertEqual(s['Own']['mask'],0)
            self.assertEqual(s['B']['mask'],0)
        for k,t in charges.items():
            self.assertEqual(t['reader_sites'],1536)
            self.assertEqual(t['visual'],1536 if k in ('B','E','Own') else 3072 if k in ('00','01') else 2304)
        for key in ('old','calls','strings','sets','bits','nest','text'):
            test=deepcopy(row)
            r=test['records'][0]
            if key=='old':r['calls']['ratio0']=[0.,0.,1,0,0,0,0,0]
            if key=='calls':r['calls']['r1.b384']=[.9,.9,5,0,0,0,0,0]
            if key=='strings':r['strings']['r1.b384']=1
            if key=='sets':test['sets']=[0,0,0,0]
            if key=='bits':test['masks']['ratio0']='0'*384
            if key=='nest':test['masks']['b384']=row['masks']['r3.b384']
            if key=='text':r['reader_text']+=1
            with self.assertRaises(AssertionError,msg=key):data.verify_display(test,prior)

    def test_matched_edges(self):
        rng=np.random.default_rng(71)
        for long in product((0,1),repeat=4):
            short=tuple(1-k for k in long)
            arms,coef=p.policy_bank(long,short)
            # Express the independent target using one witness per recipient and partner.
            y=rng.random((4,15))
            def v(i,j,a,b):
                who=j if b else i
                at=long[j if a else i]
                return y[i,3+3*who+1+at]
            results={}
            for a,b in product((0,1),repeat=2):
                label=str(a)+str(b)
                gs=[]
                for partner in (1,2,3):
                    z=sum(v(i,i^k,a,b) for i in range(4) for k in (0,partner))/8
                    gs.append(z)
                self.assertAlmostEqual(sum(sum(arms[label]['H']*y)),gs[0])
                self.assertAlmostEqual(sum(sum(arms[label]['M']*y)),sum(gs[1:])/2)
                results[label]=gs[0]-sum(gs[1:])/2
            points=dict(zip(p.TERMS,np.einsum('tij,ij->t',coef,y),strict=True))
            for label in ['01','10','11']:self.assertAlmostEqual(points['D_'+label],results[label])
            self.assertAlmostEqual(results['00'],0.)
            self.assertAlmostEqual(points['Page']-points['Rank'],results['10']-results['01'])
            self.assertAlmostEqual(points['Page']+points['Rank'],results['11'])
            self.assertAlmostEqual(points['Interaction'],results['11']-results['10']-results['01'])

    def test_uncertainty_equal_inputs(self):
        _,c=p.policy_bank((0,0,1,1),(0,1,0,1))
        v=np.zeros((4,15,5))
        v[:,:,:]=[.5,0,1,0,1]
        merged=[[i+3*k for k in range(5)] for i in range(3)]
        y=p.bound(c,v,merged)
        for key in ('D_E','D_01','Interaction','D_10-D_S','D_10-D_11','D_11-D_S','Rank'):
            self.assertTrue(np.all(y[p.TERMS.index(key)]==0),key)
        self.assertGreater(p.bound(c,v,[])[0,2],0.)
        self.assertTrue(np.array_equal(y[-1],[0.,-.5,.5,-.5,.5]))

    def test_one_reversal_per_cell(self):
        scores={'3.'+k:{'direction':'unresolved'} for k in p.TERMS}
        def run():return stats.decisions({'scores':scores},'3')
        for k,r in [('D_10','positive'),('10.H-Short','positive'),('11.M-Short','negative')]:
            scores['3.'+k]['direction']=r
        self.assertEqual(run()['10 vs Short'],'unresolved')
        scores['3.10.M-Short']['direction']='negative'
        self.assertEqual(run()['10 vs Short'],'H wins')
        for k in ('D_10','10.H-Short','10.M-Short'):
            x=scores['3.'+k]
            x['direction']='positive' if x['direction']=='negative' else 'negative'
        self.assertEqual(run()['10 vs Short'],'M wins')

    def test_gate(self):
        z=dict(calls=128,counters=dict(reverse=128,anchors=8),
               controls=[dict(cos=.998,reverse=16,changed=False) for _ in range(8)],
               fp64=[dict(member=0,swaps=0,max_raw=.00005,max_score=.0001) for _ in range(8)])
        raw.gate(z)
        for key,x in [('cos',.99),('reverse',15),('changed',True),('member',1),('swaps',1),
                      ('max_raw',.00011),('max_score',.0011)]:
            bad=deepcopy(z)
            bad['controls' if key in z['controls'][0] else 'fp64'][7][key]=x
            with self.assertRaises(AssertionError):raw.gate(bad)


if __name__=='__main__':unittest.main()

