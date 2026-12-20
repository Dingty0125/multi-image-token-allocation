"""Checks on blind decision data, conflicting grades, substitution and retained gains."""
from itertools import product
import math
from unittest import TestCase,skipIf
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import page_only as ctl, orientation as box, page_only_inputs as fixed
    from rerun import page_features as raw


@skipIf(np is None,'NumPy required by the matching input module')
class PageSummaries(TestCase):
    def test_lossless(self):
        v=([1.5,0.5]*384)[::-1]
        code=fixed.packed(v)
        self.assertEqual(fixed.unpack(code),sorted(v,reverse=True))
        with self.assertRaises(AssertionError):fixed.packed(v[:-1])
        with self.assertRaises(AssertionError):fixed.packed([.1+1.e-10]*768)
        with self.assertRaises(AssertionError):fixed.packed([-1.,3.]*384)
        with self.assertRaises(AssertionError):fixed.packed([2.]*768)

    def test_band(self):
        v=[4.,2.,1.,1.,0.]
        t=fixed.summarize(v,dict(mid=(1,3),early=(0,3)))
        self.assertEqual(t['mid'],3/8)
        self.assertEqual(t['early'],7/8)
        self.assertAlmostEqual(t['entropy'],1.75*math.log(2))
        with self.assertRaises(AssertionError):fixed.normalized([0.,0.])
        with self.assertRaises(AssertionError):fixed.summarize(v[::-1],dict(mid=(1,3)))

    def test_flip_under_concentration(self):
        x=dict(axes=[2,3],weights=fixed.packed([1.]*768))
        y=dict(axes=[8,1],weights=fixed.packed([768.]+[0.]*767))
        r=fixed.pair([x,y],'ratio')
        o=fixed.pair([x,y],'one')
        self.assertEqual([r[k]['first'] for k in fixed.RULES],[1,0,1,1])
        self.assertEqual([o[k]['first'] for k in fixed.RULES],[1,0,1,0])
        for k in fixed.RULES[1:]:
            self.assertEqual(r[k]['first'],1-fixed.pair([y,x],'ratio')[k]['first'])
            self.assertEqual(fixed.pair([x,x],'ratio')[k],dict(first=1,tie=1,gap=0))
        with self.assertRaises(AssertionError):fixed.pair([dict(x,question='ignored'),y],'ratio')


@skipIf(np is None,'NumPy required')
class SharedInputs(TestCase):
    def test_masks(self):
        x=[768.]+[0.]*767
        y=[.5,1.5]*384
        meta=dict(visual=['a'*64]*2,vision=[dict(layer=31,mean=1.,order_sha='b'*64)]*2)
        view=[dict(axes=[1,2]),dict(axes=[2,3])]
        plan=raw.masks([x,y])
        pair=raw.checked_pair([x,y],meta,plan,view)
        self.assertEqual(fixed.pair(pair,'ratio')['saliency']['first'],0)
        plan['rows'][2][0]+=1
        with self.assertRaises(AssertionError):raw.checked_pair([x,y],meta,plan,view)

    def test_singleton(self):
        x=box.values(np.zeros((1,8)))
        y=box.values(np.ones((1,8)))
        v,m,q=ctl.gallery(x,y,np.array([0]),np.ones((8,4),int))
        self.assertIsNone(m)
        self.assertIsNone(q)
        np.testing.assert_allclose(v[:,ctl.LEVELS.index('position.forward')],0)
        np.testing.assert_allclose(v[:,ctl.LEVELS.index('position.reverse')],1)
        np.testing.assert_allclose(v[:,ctl.LEVELS.index('shared')],1)

    def test_paired_extremes(self):
        # Two original rows for one input have conflicting reference grades.
        # Free one of them and one grade on two other inputs.
        a=np.array([[1,0],[0,1],[0,1],[1,.5]],float)
        b=box.values(a)
        marked=[(0,0),(2,1),(3,0)]
        for i,j in marked:b[i,j,1:]=[0.,1.]
        v=np.stack([b[:2].mean(0),b[2],b[3]])
        x,y=[v[:,j,None,:].repeat(8,axis=1) for j in range(2)]
        h=np.array([1,1,0])
        bits=np.tile([1,0,0,1],(8,1))
        _,vec,q=ctl.gallery(x,y,h,bits)
        co=ctl.COLUMNS
        self.assertEqual(len(co),30)
        def evaluate(a):
            z=np.stack([a[:2].mean(0),a[2],a[3]])
            def score(i,b):return z[i,1-int(b)]
            now=np.mean([score(i,h[i]) for i in range(3)])
            other=np.mean([score(i,h[j]) for i in range(3) for j in range(3) if i!=j])
            coin=z.mean()
            vals=[now-coin,other-coin]
            for t in bits[0]:
                static=np.mean([score(i,t) for i in range(3)])
                vals.append(static-coin)
                for s in (t,1-t):
                    pooled=np.mean([score(i,s) for i in range(3)])
                    vals.extend([now-pooled,other-pooled,2*pooled-now-coin])
            return np.array(vals+[now-other])
        choices=[]
        for state in product((0.,1.),repeat=3):
            u=a.copy()
            for ij,s in zip(marked,state):u[ij]=s
            choices.append(evaluate(u))
        truth=np.stack([evaluate(a),np.min(choices,axis=0),np.max(choices,axis=0)],axis=1)
        np.testing.assert_allclose(np.vstack((vec[0],q[0])),truth,atol=1e-14)

    def test_same_decision_cancels(self):
        x=np.tile([.5,0,1],(4,8,1))
        y=x.copy()
        _,v,q=ctl.gallery(x,y,np.ones(4,int),np.ones((8,4),int))
        np.testing.assert_array_equal(q,0)
        for k in ('current','borrowed'):
            np.testing.assert_array_equal(v[:,ctl.COLUMNS.index('saliency.forward.'+k)],0)
        self.assertGreater(v[0,ctl.COLUMNS.index('saliency.forward.half'),2],0.)

    def test_predicates_are_distinct(self):
        positive=dict(sim_lo=.01,sim_hi=.02)
        negative=dict(sim_lo=-.01,sim_hi=-.001)
        test={k:positive for k in ctl.COLUMNS}
        test['saliency.reverse.half']=negative
        test['variation.forward.borrowed']=dict(sim_lo=0.,sim_hi=.2)
        test['variation.reverse.current']=dict(est=0.)
        q=ctl.decision(test)
        self.assertFalse(q['current_above_all'])
        self.assertFalse(q['borrowed_above_all'])
        self.assertTrue(q['directions']['variation.forward']['majority'])
        self.assertFalse(q['below_half_both']['saliency'])
        test['R']=negative
        test['variation.forward.borrowed']=positive
        test['saliency.forward.half']=negative
        q=ctl.decision(test)
        self.assertTrue(q['below_half_both']['saliency'])
        self.assertTrue(q['borrowed_above_all'])
        self.assertFalse(q['borrowed_gain_above_all'])
