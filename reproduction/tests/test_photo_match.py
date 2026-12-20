"""Synthetic checks for linked photograph panels, grades and simultaneous calibration."""
from itertools import product
import unittest

import numpy as np
from analysis import photo_match as a


class MatchedPhotos(unittest.TestCase):
    def test_parity(self):
        raw=np.tile(np.arange(18),(2,1))
        raw[:,[9,13,17]]=raw[:,[0,4,8]]
        u,v=a.orient(raw,np.array([0,1]))
        self.assertEqual(u.tolist(),[[4,8,5,7,14,16],[4,0,3,1,12,10]])
        self.assertEqual(v.tolist(),[0,8])
        for col in (9,13,17):
            bad=raw.copy()
            bad[1,col]+=1
            with self.assertRaises(AssertionError):a.orient(bad,np.array([0,1]))

    def test_detector(self):
        scores=np.repeat([[3,1],[-2,1],[0,0]],2,axis=0)
        self.assertEqual(a.choice(scores,np.tile([0,1],3)).tolist(),[0,1,1,0,0,0])

    def test_exhaustive(self):
        raw=list(product(range(2),repeat=6))
        z=np.asarray(raw)
        expect=[]
        for b,o,m,c,r,s in raw:
            x=int(b<o)
            expect.append([x,x*(m-c),x*(r-s),x*(r+c-m-s)])
        self.assertEqual(a.terms(z).tolist(),expect)
        y=a.detail(z,np.arange(64)//4)
        self.assertEqual(y["matrix"],[[1]*4]*4)
        self.assertEqual([y[k] for k in ("gain","movement","forward","reverse","direct","residual")],
                         [16,12,1,1,0,0])
        self.assertEqual(a.membership(z,z),dict(retained=16,lost=0,added=0,other=48))
        self.assertEqual(a.membership(1-z,z),dict(retained=0,lost=16,added=16,other=32))

    def test_switch(self):
        z=np.array([[0,1,0,1,1,0],[0,1,1,1,1,0],[0,0,1,0,0,1],[1,1,1,0,0,1]])
        y=a.detail(z,np.arange(4)//2)
        self.assertEqual(y["gain_pairs"],1)
        self.assertEqual(y["counts"],dict(P=-1,Q=2,delta=3))
        self.assertEqual(y["points"],dict(P=-25.,Q=50.,delta=75.))
        self.assertEqual(y["direct"],2)
        self.assertEqual(y["residual"],1)
        self.assertEqual(y["ordinary"],dict(P=1,Q=0,delta=-1))
        self.assertEqual(y["outside"],dict(P=2,Q=-2,delta=-4))
        w=(z[:1]*0).astype(bool)
        w[0,:2]=True
        free=a.freedom(z[:1],w,np.array([0]))
        self.assertEqual(free["bounds"],dict(gain=[0,1],P=[-1,0],Q=[0,1],delta=[0,2]))
        self.assertEqual(free["clear"]["gain"],0)
        self.assertEqual(a.limits((-1,)*6).tolist(),[[0,1],[-1,1],[-1,1],[-2,2]])

    def test_all_flag_masks(self):
        z=np.array([[0,1,0,1,1,0],[1,0,1,0,1,0],[0,0,0,1,1,1]])
        for flags in product([False,True],repeat=6):
            on=np.tile(flags,(3,1))
            free=a.freedom(z,on,np.arange(3))
            rows=[]
            for x in z:
                vals=[]
                for p in product(range(2),repeat=6):
                    b,o,m,c,u,v=np.where(flags,p,x)
                    g=int(o>b)
                    vals.append([g,g*(m-c),g*(u-v),g*(u-v-m+c)])
                rows.append(np.array([np.min(vals,axis=0),np.max(vals,axis=0)]).T)
            self.assertEqual(list(free["bounds"].values()),np.sum(rows,axis=0).tolist())

    def test_contrast_order(self):
        def fake(p,q,d):
            return {k:dict(low=x,high=x) for k,x in zip(a.LEVELS,(p,q,d),strict=True)}
        for p,q,d in product([None,-1,0,1],repeat=3):
            self.assertEqual(a.judge(fake(p,q,d))["reversal"],(p,q,d)==(-1,1,1))

    def test_strict_zero(self):
        # The 95,000th absolute difference is exactly four forward switches.
        x=np.zeros((136,3))
        y=np.zeros((157,3))
        x[4:8]=[-12.5,12.5,25.]
        for active in (False,True):
            if active:y[1:5]=[-75.,75.,150.]
            items,meta=a.simultaneous([x,y])
            self.assertEqual(meta["calibrated"],6 if active else 3)
            self.assertEqual([items[0]["high"],items[1]["low"],items[2]["low"]],[0.]*3)
            decision=a.judge(dict(zip(a.LEVELS,items[:3],strict=True)))
            self.assertFalse(decision["reversal"])
            self.assertFalse(decision["toward_M"])

    def test_paired_draws(self):
        x=np.array([[0,1,1],[-1,0,1],[1,-1,-2]],dtype=float)
        y=np.array([[1,1,0],[0,0,0]],dtype=float)
        draws=1039
        intervals,meta=a.simultaneous((x,y),draws,989,134)
        dev=[]
        rng=np.random.Generator(np.random.PCG64(134))
        for arr in (x,y):
            n=len(arr)
            ids=rng.integers(0,n,(draws,n),dtype=np.int64)
            dev.append(np.stack([np.mean(arr[v],axis=0)-arr.mean(axis=0) for v in ids]))
        z=np.column_stack(dev)[:,:5]
        std=np.sqrt(np.sum((z-z.mean(axis=0))**2,axis=0)/(draws-1))
        expected=sorted(np.max(abs(z)/std,axis=1))[988]
        self.assertAlmostEqual(expected,meta["critical"])
        self.assertIsNone(intervals[-1]["low"])
        self.assertEqual(meta["calibrated"],5)
        for s,entry in zip(std,intervals[:5],strict=True):
            self.assertAlmostEqual(entry["high"]-entry["low"],2*expected*s)
        flat,meta=a.simultaneous([np.repeat(x[:1],3,axis=0)],40,38)
        self.assertIsNone(meta["critical"])
        self.assertTrue(all(v["high"] is None for v in flat))


if __name__=="__main__":unittest.main()
