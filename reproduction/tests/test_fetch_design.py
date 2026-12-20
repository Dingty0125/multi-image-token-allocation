"""Structural checks for the document readouts, independent of model weights or downloads."""
import unittest
import math
import random
import numpy as np
from rerun import fetch_geometry as geo,fetch_reference as ref
from rerun.fetch import fetch_design as d


class Retrieval(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(d.select([-5,0,0,0]),([1,2,3,0],[1,2],0))
        self.assertEqual(d.select([-2,-5,-1]),([2,0,1],[0,2],1))
        for bad in ([1.], [2,math.nan], [math.inf,0]):
            with self.assertRaises(AssertionError):d.select(bad)

    def test_settings(self):
        self.assertEqual(d.NAMES,['U'+str(j) for j in (0,1,2,4,8,12,14,15,16)]+
                         ['X'+str(j) for j in (0,1,2,4,8,12,14,15,16)]+['V8','V14','Hard16'])
        for w in (0,1):
            recipe=ref.confirm_ids(w)
            reverse=d.branch(w,(3,2,1,0))
            self.assertEqual([(3-i,m,n) for i,m,n in recipe],reverse)
            for j,(i,m,n) in enumerate(recipe):
                self.assertEqual(m+n,384)
                k,l=geo.active(w)[j]
                self.assertEqual(k+l,384)
                self.assertTrue((k>0 or not m) and (l>0 or not n))
                def bias(amount,count):
                    return math.log(amount/count) if amount else -math.inf
                vals=(bias(m,k),bias(n,l))
                self.assertAlmostEqual(math.exp(vals[0])*k,m)
                self.assertAlmostEqual(math.exp(vals[1])*l,n)
                self.assertEqual((k,l)==(m,n),j in (4,15,19,20))
            for j in (0,9):self.assertEqual(recipe[j][1+w],0)
            for j in (8,17,20):self.assertEqual(recipe[j][2-w],0)

    def test_layout(self):
        rng=random.Random(261365)
        for n in (1,2,12,300,768):
            sal=[[rng.randrange(n) for _ in range(768)] for _ in range(2)]
            for w in (0,1):
                groups=ref.direct(sal,w)
                self.assertEqual(groups,d.layouts(ref.ranks(sal),w))
                (u,v,t,h),(b,c,x,y)=groups
                self.assertEqual([u,v,h],[b,c,y])
                self.assertEqual(v,t)
                self.assertEqual(len(set(x)),240)
                self.assertEqual(set(x),set(u)&set(v))
                self.assertTrue(all(p//768==w for p in h))
                pool=[i for i in u if i//768==w]
                self.assertEqual([q for p,q in zip(t,x) if p!=q],
                                 [pool[round((j+.5)*4/3-.5)] for j in range(144)])
                self.assertTrue(all((p==q)==(p in u) for p,q in zip(t,x)))
                pos,vi,cut=geo.layout.qwen(2,33)
                self.assertEqual((cut,pos.shape,pos[0,-1]),(1554,(3,1592),119))
                keep,z=geo.reconstruct((pos,vi,cut),groups,[0,1,2,3])
                self.assertEqual(keep.shape,(4,440))
                self.assertTrue(np.array_equal(z[:,1],z[:,2]))
                self.assertTrue(all({14,783,784,1553}.issubset(r) for r in keep.tolist()))
                self.assertTrue(all(np.array_equal(row[402:],np.arange(1554,1592)) for row in keep))

    def test_invalid(self):
        with self.assertRaises(AssertionError):d.layouts([[0]*768]*2,0)
        with self.assertRaises(AssertionError):d.layouts([range(768)]*2,2)
        with self.assertRaises(AssertionError):d.branch(0,(0,0,1,2))


class Register(unittest.TestCase):
    def test_time(self):
        table={k:dict(encodings=[.10,.30],readings=[[.1,.2,.3],[.2,.5,.2]]) for k in d.PANELS}
        z=d.forecast(95,34,16,table)
        low=120+math.ceil(1.25*(120+900+2382*.22+2393*.90+300))
        self.assertEqual(z['P'],low)
        self.assertTrue(z['fits'])
        table['external']['readings'][1]=[3.,1.,4.]
        self.assertEqual(d.forecast(100,40,70,table)['panels']['external']['Q'],3.)
        table['long']['readings'][0]=[5.,2.,3.]
        self.assertFalse(d.forecast(200,1,1,table)['fits'])
        for elapsed in (0,901):
            with self.assertRaises(AssertionError):d.forecast(elapsed,2,3,table)
        table['long']['encodings'][0]=math.nan
        with self.assertRaises(AssertionError):d.forecast(10,1,1,table)

    def test_forecast_mixed_rounding(self):
        t={'long':dict(encodings=[.44,.44],readings=[[1.0000000000000002]*3]*2),
           'external':dict(encodings=[.5,.5],readings=[[1.3]*3]*2)}
        # The exact recorded operands put the ceiling just above the last admissible second.
        z=d.forecast(893,1,1,t)
        self.assertEqual(z['P'],6308)
        self.assertFalse(z['fits'])
        self.assertTrue(d.forecast(892,1,1,t)['fits'])

    def test_final_eos(self):
        rec=dict(generated=32,tokens=[3]*31+[151645],top=[[3,4]]*31+[[151645,5]],
                 logits=[[7.,6.]]*32,gaps=[1.]*32,pred='test',capped=False,margin=1.)
        self.assertEqual(geo.sequence(rec),32)
        with self.assertRaises(AssertionError):geo.sequence(dict(rec,capped=True))
        tied=dict(rec,tokens=[3]*32,capped=True,gaps=[1.]*31+[0.],logits=[[7.,6.]]*31+[[6.,6.]])
        self.assertEqual(geo.sequence(tied),32)
        with self.assertRaises(AssertionError):geo.sequence(dict(tied,margin=2.))
        with self.assertRaises(AssertionError):geo.sequence(dict(tied,logits=tied['logits'][:-1]))
        with self.assertRaises(AssertionError):geo.sequence(dict(rec,tokens=[151645]*32))
        with self.assertRaises(AssertionError):geo.sequence(dict(tied,logits=rec['logits']))


if __name__=='__main__':unittest.main()
