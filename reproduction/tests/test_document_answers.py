"""Finite examples independent of the measured rankings and generated predictions."""
from fractions import Fraction as F
from collections import Counter
from itertools import permutations,product
from math import sqrt,log
import json,unittest
import numpy as np
from analysis import document_answers as qa
from rerun.programs import document_draw as d


class Sampling(unittest.TestCase):
    def test_digest(self):
        sample=json.loads((qa.doc.data.DATA/qa.DRAW).read_bytes())
        sizes={k:[[len(v),len(v[0][1])] for v in sample[k]] for k in d.PANELS}
        self.assertEqual(d.validate(sample,sizes),qa.SHA)
        for k,v in sizes.items():
            self.assertEqual((len(v),sum(x for x,y in v),sum(y for x,y in v),sum(x*y for x,y in v)),d.SIZES[k])

    def test_unbiased_over_all_small_draws(self):
        # Iterate every donor permutation and physical-page permutation for each focal recipient.
        for h,m in [([0,1],2),([0,0,0],4),([1,2,3],4),([2,1,2,3],4),([0,2,2,3],5),([0,1,3,2],4)]:
            n=len(h)
            perms=[([j for j in range(n) if j!=i],list(range(m))) for i in range(n)]
            for mode,i in product(d.MODES,range(n)):
                donors=[j for j in range(n) if j!=i]
                expected=Counter(h[j] for j in donors)
                totals={p:Counter() for p in qa.LEVELS}
                seen=0
                for order,slots in product(permutations(donors),permutations(range(m))):
                    perms[i]=(order,slots)
                    r=d.assign(h,m,perms,mode)[i]
                    left=[j for j in donors if h[j] not in (h[i],0)]
                    self.assertEqual(r['borrow_mass'],len(left) if mode=='limited' else 0)
                    must={0,h[i]} if mode=='limited' else {0,*h}
                    if left and mode=='limited':must.add(h[next(j for j in order if j in left)])
                    self.assertEqual(r['ref_mass'],m-len(must))
                    need=set(must)
                    if len(must)<m:need.add(next(s for s in slots if s not in must))
                    self.assertEqual(sorted(need),r['cols'])
                    for p,x in d.weights(r,n,m).items():
                        totals[p].update(dict(zip(r['cols'],x,strict=True)))
                    seen+=1
                for t in range(m):
                    target={'C':int(t==h[i]),'F':int(t==0),'O':F(expected[t],n-1),'Z':F(1,m),'Share':F(h.count(t),n)}
                    for p,v in target.items():self.assertEqual(totals[p][t]/seen,v)

    def test_shifts(self):
        for n in range(2,10):
            donors=np.asarray([[(j+t)%n for j in range(n)] for t in range(1,n)])
            np.testing.assert_array_equal(np.sort(donors,axis=1),np.tile(np.arange(n),(n-1,1)))
            for j,v in enumerate(donors.T):self.assertEqual(set(v),set(range(n))-{j})

    def test_aligned_change(self):
        h=[1,2,1,1]
        sample=[([j for j in range(4) if j!=i],list(range(4))) for i in range(4)]
        row=d.assign(h,4,sample,'full')[0]
        gr=[0,1,.5,.75]
        ans=[[[gr[j],gr[j],3,0,0,0,0,0]] for j in row['cols']]
        r=qa.per_request(row,4,4,ans,h,0,'MP',F(1,4),{'main'})
        self.assertEqual(r['changes'],F(1,3))
        v=dict(zip(qa.TERMS,r['value'][0],strict=True))
        self.assertAlmostEqual(v['C-O'],1/6)
        self.assertAlmostEqual(v['Share'],.875)
        self.assertAlmostEqual(v['Z'],.5625)
        self.assertAlmostEqual(v['J'],v['O-Z']-v['C-O'])
        self.assertAlmostEqual(v['J_first'],v['J']+v['Z']-v['F'])
        self.assertAlmostEqual(r['value'][1,qa.TERMS.index('O')],2/3)

    def test_residual_mass(self):
        out=qa.bounds([F(1,8),F(1,12)],Counter())
        self.assertEqual(out['radius']['O'],sqrt(log(8/.05)/16))
        self.assertAlmostEqual(out['radius']['J'],sqrt(log(8/.05)/4)+sqrt(log(8/.05)/24))
        self.assertEqual(qa.bounds([0,0],Counter())['radius']['J'],0)

    def test_free_one_grade_per_physical_call(self):
        for h in ([0,1,2],[1,2,1],[1,1,1]):
            p=[([j for j in range(3) if j!=i],list(range(4))) for i in range(3)]
            r=d.assign(h,4,p,'limited')[0]
            coeff=qa.coefficients(r,3,4)
            x=np.asarray([.7,.6,.2,.4])[:len(coeff)]
            for mask in product((False,True),repeat=len(x)):
                f=np.asarray(mask)
                low,high=qa.perturb(coeff,x,f)
                vals=[np.where(f,y,x)@coeff for y in product((0.,1.),repeat=len(x))]
                np.testing.assert_allclose(low,np.min(vals,axis=0),atol=1e-12)
                np.testing.assert_allclose(high,np.max(vals,axis=0),atol=1e-12)

    def test_duplicate_targets(self):
        a=[0,1,32,1,0,1,1,0];b=[0,0,32,1,0,1,1,0]
        self.assertEqual(qa.credits([[a,b]]).tolist(),[[0,0,.5,.5]])
        self.assertEqual(qa.credits([[[.75,.75,3,0,0,0,0,0]]]).tolist(),[[.75,0,.75,0]])
        bad=b.copy();bad[3]=0
        with self.assertRaises(AssertionError):qa.credits([[a,bad]])

    def test_degenerate(self):
        x=np.zeros((qa.doc.SAMPLES,4))
        out=qa.joint(qa.PRIMARY,x[0],x)
        self.assertEqual(out,dict(valid=False,supported=False))

    def test_false_conjunction(self):
        rng=np.random.default_rng(44)
        z=np.array([.2,.4,.2,.001])
        u=z+rng.normal(size=(qa.doc.SAMPLES,4))*.05
        q=qa.joint(qa.PRIMARY,z,u)
        self.assertEqual(q,qa.doc.simultaneous(z,u))
        self.assertFalse(q['supported'])
        self.assertLess(q['interval']['External.-J']['low'],0)

    def test_paid_lengths(self):
        obj=dict(denominators=[2],long=[dict(unit=0,length=[1,3],targets=[[0],[1]],pixel=list(range(6)))])
        x=qa.protocol_cost(obj,'long')
        self.assertEqual(x,dict(reader=384,current=1152,other=1152,share=576,selector_text=246,share_text=123))

    def test_time_selection(self):
        from rerun.long_answers import ceiling
        costs=[1,1,2,2]
        grant=[]
        for mode in d.MODES:
            seen=[]
            for a,b in product(permutations(range(4)),repeat=2):
                rows=d.assign([0,0],4,[([1],a),([0],b)],mode)
                v=[dict(zip(r['cols'],r['Z'])).get(1,0)/4 for r in rows]
                slots=set(x for r in rows for x in r['cols'])
                cost=sum(costs[t] for t in slots)
                count,pages,cap=ceiling([0,0],costs,mode)
                self.assertEqual((count,pages,cap),(4,3,5))
                self.assertLessEqual(cost,cap)
                grant.append(cap<=2)
                seen.append((cost,sum(v)/2))
            small=[v for t,v in seen if t<=2]
            self.assertEqual(len(seen),576)
            self.assertEqual(len(small),64)
            self.assertEqual(sum(small)/len(small),.75)
            self.assertEqual(sum(v for t,v in seen)/576,.25)
        self.assertEqual(set(grant),{False})

    def test_calls_without_the_draw(self):
        from rerun.long_answers import ceiling
        for mode in d.MODES:
            for n,m in ((2,4),(3,4),(4,5),(3,2)):
                for h in product(range(m),repeat=n):
                    h=list(h)
                    perms=[([j for j in range(n) if j!=i],list(range(m))) for i in range(n)]
                    costs=list(range(1,m+1))
                    count,pages,cap=ceiling(h,costs,mode)
                    for perm in (perms,[(a[::-1],b[::-1]) for a,b in perms]):
                        rows=d.assign(h,m,perm,mode)
                        union={t for r in rows for t in r['cols']}
                        self.assertEqual(sum(len(r['cols']) for r in rows),count)
                        self.assertLessEqual(len(union),pages)
                        self.assertLessEqual(sum(costs[t] for t in union),cap)

    def test_malformed(self):
        with self.assertRaises(AssertionError):d.assign([1,0],2,[([1],[0,1]),([0],[0,0])],'limited')
        with self.assertRaises(AssertionError):d.assign([1,0],2,[([1],[0,1]),([1],[0,1])],'limited')
        with self.assertRaises(AssertionError):d.assign([1,2],2,[([1],[0,1]),([0],[0,1])],'limited')
