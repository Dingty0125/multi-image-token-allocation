"""Independent finite checks for the four-request variance and call ledgers."""
import json,unittest
from math import fsum
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations,product
from test_pairing_bounds import direct,sets,two

try:
    import numpy as np
    from test_arrival_stats import synthetic
    from analysis import pairing_probe as app,pairing_range as group
    from analysis import switch_sampling as sp, switch_budget as costs, four_requests as local
except ModuleNotFoundError as err:
    if err.name!='numpy':raise
    np=None


def variance_credit(tables,long,short):
    n=len(long[0])
    totals=[]
    for g in (range(n) if n%2 else [None]):
        scores=[direct(tables,long,short,g,k) for k in sets([i for i in range(n) if i!=g])]
        mean=sum(scores)/len(scores)
        totals.append(sum((x-mean)**2 for x in scores)/len(scores))
    return sum(totals)/len(totals)


def single(panel,n=4):
    data=synthetic(panel)
    if panel!='window':data=[next(t for t in data if len(t['questions'])==n)]
    else:data=data[:2]
    return group.cases(panel,data)


@unittest.skipIf(np is None,'needs NumPy')
class Four(unittest.TestCase):
    def test_coefficient_and_discrete_cases(self):
        self.assertEqual([local.factor(n) for n in range(1,7)],[0,0,0,F(1,3),F(16,75),F(4,15)])
        h=[0,0,1,1]
        x=two(h,[0]*4)
        z=local.design([h],2)
        delta,v=local.check_point(np.array([x]),[h],z)
        np.testing.assert_equal(delta,[.5,.5,0.])
        self.assertEqual(v,F(1,18))
        self.assertEqual(z['cost'].tolist(),[8,8,0])
        self.assertEqual((z['calls'],z['extra']),(8,4))
        reverse=two(h,[1]*4,[0]*4)
        mixed=np.array([x,reverse])
        d,u=local.check_point(mixed,[h,h],local.design([h,h],2))
        np.testing.assert_equal(d,[0.]*3)
        self.assertEqual(u,0)

    def test_rewiring_identity(self):
        rng=np.random.default_rng(2622)
        for n,m in product(range(4,9),[2,3]):
            d=2 if m==2 else 1
            v=rng.choice([0.,.5,.9,.625,1.],size=(d,n,m+3))
            h,s=[rng.integers(m,size=(d,n)).tolist() for _ in range(2)]
            a=local.design(h,m)
            y,v0=local.check_point(v,h,a)
            self.assertEqual(v0,variance_credit(v.tolist(),h,s))
            self.assertTrue(np.all(abs(y)<=a['b']+1.e-14))
            s2=np.zeros_like(s).tolist()
            self.assertEqual(v0,variance_credit(v.tolist(),h,s2))

    def test_rectangular_bounds(self):
        h=[[0,1,1,0]]
        v=two(h[0],[1.,.5,1.,0.],[1.,1.,0.,1.])
        info=local.design(h,2)
        x=np.repeat(np.array([v])[...,None],5,axis=-1)
        flagged=[(0,i,k) for i in range(4) for k in [0,1]]
        for idx in flagged:x[idx][1:]=[0.,1.,0.,1.]
        low,high=local.flags(x,info,1)
        trial=[]
        for patch in product([0.,1.],repeat=len(flagged)):
            at=x[...,0].copy()
            for idx,b in zip(flagged,patch,strict=True):at[idx]=b
            trial.append(local.check_point(at,h,info)[0]**2)
        np.testing.assert_equal(low,np.min(trial,0))
        np.testing.assert_equal(high,np.max(trial,0))
        np.testing.assert_equal(high,info['b']**2)
        # The variance endpoints need not be attained by a single completion of all calls.
        self.assertGreaterEqual(high.mean(),np.max(np.mean(trial,axis=1)))

    def test_support_and_union(self):
        for panel,m in [('double',2),('triple',3),('window',2)]:
            st,a,co=sp.prepare(single(panel),m)
            for prepaid in [False,True]:
                laws=sp.proposals(a,prepaid)
                for code,(p,meta) in laws.items():
                    self.assertTrue(np.all(p[a['u']>0]>0))
                    selectors,reads=costs.fees(a,p)
                    groups=[set(a['query'][a['probe']==t]) for t in range(3)]
                    actual=fsum(p[x]*p[y]*len(groups[x]|groups[y]) for x,y in product(range(3),repeat=2))
                    self.assertAlmostEqual(sp.union(reads,2),actual)
                    self.assertTrue(np.allclose(selectors,1))
                    if code=='bound':self.assertAlmostEqual(meta['max_contribution'],sum(a['u']))
                vals=[z['product_bound'] for p,z in laws.values()]
                self.assertAlmostEqual(min(vals),vals[-1])

    def test_no_active(self):
        st,a,rows=sp.prepare(single('double',2),2)
        self.assertIsNone(a)
        self.assertEqual(st['probes'],0)
        cases=single('triple')
        for _,t in cases:
            for data in t.values():data[-2][0][:]=[2]*4
        st,a,rows=sp.prepare(cases,3)
        self.assertEqual(st['active'],0)
        p=sp.proposals(a)
        self.assertEqual(set(p),{'uniform'})
        self.assertEqual(st['exact'],0)
        self.assertEqual(sp.evaluate(rows,a,p,'3.one',0)['variance'],0.)
        for mode in ('given_C','screen'):
            self.assertEqual(costs.budgets(a,p['uniform'][0],mode,1)['threshold'],1)
        self.assertEqual(costs.budgets(a,p['uniform'][0],'given_C',1)['exact'],0)
        b=single('window')
        for _,t in b:
            for data in t.values():data[0][:]=1.
        st,a,rows=sp.prepare(b,2)
        self.assertGreater(st['active'],0)
        m=sp.evaluate(rows,a,sp.proposals(a),'7.ratio',0)
        self.assertGreater(st['upper_bound'],0)
        self.assertEqual(m['variance'],0)

    def test_matched_cost(self):
        initial,per,price=costs.effort(np.array([.25,.75]),np.array([.125,.875]),'lazy',1)
        self.assertEqual(initial,0)
        self.assertEqual(per,2)
        self.assertIsNone(costs.mixture(1.,price,True))
        for cached in (False,True):
            m=costs.mixture(3.5,price,cached)
            self.assertEqual(m['high'],m['low']+1)
            a,b,w=m['low'],m['high'],m['probability_high']
            self.assertAlmostEqual((1-w)*price(a,cached)+w*price(b,cached),3.5)
            self.assertAlmostEqual((1-w)/a+w/b,m['mse_factor'])

    def test_equal_classical_table(self):
        galleries=synthetic('window')
        result=app.report('window',galleries)
        self.assertEqual(result,json.loads(json.dumps(result,allow_nan=False)))
        cells=result['panels']['default.score']
        self.assertEqual(result['work']['probes'],119*3)
        for c,v in cells.items():
            self.assertAlmostEqual(sum(v['components'].values()),v['variance'])
            self.assertAlmostEqual(v['zero_mass'],v['zero']/119)
            self.assertLessEqual(v['variance'],result['work']['upper_bound']+1.e-14)
            for name,t in v['moments'].items():
                self.assertAlmostEqual(t['mse']['16']*16,t['variance'])
                self.assertLessEqual(t['max_contribution'],result['proposals']['cold'][name]['max_contribution']+1.e-14)
        prices=result['prices']
        one=prices['plans']['lazy']['uniform']['ledger']['1']['calls']
        self.assertAlmostEqual(one['selectors'],8)
        self.assertAlmostEqual(prices['plans']['screen']['uniform']['one_cell']['setup'],952)
        self.assertAlmostEqual(prices['fixed']['full']['all_cells']/384,13*952)

    def test_integer_cancellation(self):
        h=[[0,0,1,1]]
        z=local.design(h,2)
        for own,opposite,zero in [([0,0,.5,.6],[.5,.6,0,0],True),([0,0,.8,.8],[.5,.6,0,.5],False)]:
            x=np.asarray([two(h[0],opposite,own)])
            cells=np.repeat(x[...,None],5,axis=-1)
            nominal=local.check_point(x,h,z)[1]
            self.assertEqual(nominal==0,zero)
            for k in (1,3):
                lo,hi=local.flags(cells,z,k,exact=True)
                self.assertEqual((lo,hi),(nominal,nominal))

    def test_all_eligible(self):
        for name,m,n in [('double',2,813),('triple',3,334),('window',2,952)]:
            inputs=group.cases(name,synthetic(name))
            st,a,sets=sp.prepare(inputs,m)
            account=costs.accounts(sets,a,sp.proposals(a),sp.proposals(a,True),m)
            all_=costs.inclusive(inputs,account['fixed'],m)
            self.assertEqual(all_['C']['all_cells'],384*7*n)
            self.assertEqual(all_['full']['one_cell'],384*(m+1)*n)
            self.assertEqual(all_['union_C']['reads'],n+st['exact_extra'])
            for table in ('C','full'):
                for cell in group.CELLS:
                    length=prompt=0
                    for meta,arms in inputs:
                        if meta['n']<2:continue
                        _,out,selector,text,choices,_=arms[cell]
                        for d,row in enumerate(choices):
                            for i,slot in enumerate(row):
                                for page in (range(m) if table=='full' else (slot,)):
                                    length+=int(out[d,i,page])
                                    prompt+=int(text[d,i])
                    self.assertEqual(all_[table]['by_cell'][cell],dict(generated=length,reader_text=prompt))

    def test_odd_size_and_exclusions(self):
        for name,number in [('double',25068),('triple',5484)]:
            r=app.report(name,synthetic(name))
            self.assertEqual(r['work']['probes'],number)
            for v in r['panels']['default.score'].values():
                self.assertAlmostEqual(fsum(x['mass'] for x in v['sizes'].values()),1.)
                for n in ('2','3'):
                    self.assertEqual(v['sizes'][n]['weighted_variance'],0.)
                    self.assertEqual(v['sizes'][n]['mass'],v['sizes'][n]['zero_mass'])
            self.assertEqual(r['work']['full_eligible'],r['design']['eligible_inputs']*(2 if name=='double' else 3))


if __name__=='__main__':unittest.main()
