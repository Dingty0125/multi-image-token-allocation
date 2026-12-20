"""Exhaust all small joint outcomes without relying on a matching formula."""
from itertools import product,combinations_with_replacement
import unittest
import numpy as np
from analysis import gain_turnover as t


def disclosures(n):
    # None is outside the gain row. Both kinds of zero gain can be freely relabeled.
    labels=(None,-1,0,1)
    rows=tuple(product(labels,repeat=2))
    tables={}
    for choices in combinations_with_replacement(rows,n):
        joint=[(x,y) for x,y in choices if x is not None and y is not None]
        on_common=sum(y-x for x,y in joint)
        low=[x for x,y in choices if x is not None]
        high=[y for x,y in choices if y is not None]
        def keys(z):
            g,h=len(z),sum(z)
            return t.Counts(g,h,None,None),t.Counts(g,h,z.count(-1),z.count(1))
        for a,b in zip(keys(low),keys(high),strict=True):
            for k in (None,len(joint)):
                v=tables.setdefault((a,b,k),[on_common,on_common])
                v[0]=min(v[0],on_common)
                v[1]=max(v[1],on_common)
    return tables


class Check(unittest.TestCase):
    def test_enumerate(self):
        for n in range(6):
            for (a,b,k),bounds in disclosures(n).items():
                self.assertEqual(t.exact(n,a,b,k),bounds,(n,a,b,k))
                if k is None:
                    delta=b.h-a.h
                    left,right=delta-bounds[1],delta-bounds[0]
                    self.assertEqual(t.forced(a,b),left if left>0 else min(0,right))
                x,y=t.quick(a,b)
                self.assertTrue(x<=bounds[0]<=bounds[1]<=y)

    def test_rejections(self):
        with self.assertRaises(AssertionError):t.counts(8,9,0)
        with self.assertRaises(AssertionError):t.counts(8,3,-4)
        with self.assertRaises(AssertionError):t.counts(8,3,0,2,2)
        with self.assertRaises(AssertionError):t.counts(8,5,3,None,3)
        a=t.counts(8,6,0)
        b=t.counts(8,4,-4)
        with self.assertRaises(AssertionError):t.exact(8,a,b,1)
        with self.assertRaises(AssertionError):t.exact(8,a,b,5)
        with self.assertRaises(AssertionError):t.exact(8,a,t.counts(8,2,1,0,1))

    def test_ambiguous_sign(self):
        # Same endpoint totals, different shared contributions or no net change.
        g=np.array([[1,1,0,0],[1,0,0,1]])
        x=t.summary(g,np.array([[1,-1,0,0],[-1,0,0,1]]),group=2)
        self.assertEqual(x['net'],0)
        self.assertEqual((x['shared'],x['membership']),(-2,2))
        self.assertEqual(x['bounds']['pool_table']['shared'],[-2,2])
        self.assertEqual(x['bounds']['group_table_k']['shared'],[-2,0])
        self.assertFalse(any(q['required'] for q in x['bounds'].values()))

    def test_every_release_on_one_request(self):
        # 3^8 partial assignments and all 256 possible final binary grades.
        from itertools import product
        from analysis.gain_turnover import envelope,robust
        candidates=np.asarray(list(product((0,1),repeat=8)),dtype=int)
        def h(z):
            b,m,c,o=z.T
            g=(1-b)*o
            return g,g*(m-c)
        u,v=h(candidates[:,:4])
        w,x=h(candidates[:,4:])
        # Only one possible matching at N=1.
        contribution=x-v-u*w*(x-v)
        cache={}
        for partial in product((0,1,2),repeat=4):
            row=np.array(partial)[:,None]
            cache[partial]=envelope(row%2,row==2)
        for p,a in cache.items():
            for q,b in cache.items():
                state=np.asarray(p+q)
                cost=((state!=candidates)&(state!=2)).sum(1)
                bad=int(cost[contribution<=0].min())
                good=int(cost[contribution>=0].min())
                self.assertEqual(robust(a,b),bad-good)

    def test_disjoint_choices(self):
        # One large side with all M-only and no low gains, plus optional flags.
        lo=np.tile([[1],[0],[0],[0]],(1,4))
        hi=np.tile([[0],[1],[0],[1]],(1,4))
        lf,hf=lo*0,hi*0
        hf[1,0]=1
        lf[0,0]=lf[3,0]=1
        a=t.envelope(lo,lf)
        b=t.envelope(hi,hf)
        self.assertEqual(t.robust(a,b),2)
        self.assertEqual(t.robust(b,a),-2)
        # Two further paid changes suffice and every single change fails.
        for loc in range(32):
            cases=(lo.copy(),hi.copy())
            cases[loc//16].flat[loc%16]^=1
            self.assertGreater(t.robust(t.envelope(cases[0],lf),t.envelope(cases[1],hf)),0)
        hi[1,1:3]=0
        self.assertEqual(t.robust(a,t.envelope(hi,hf)),0)

    def test_quick_loose(self):
        a=t.counts(6,3,0)
        self.assertEqual(t.quick(a,a),[-3,3])
        self.assertEqual(t.exact(6,a,a),[-2,2])
        self.assertEqual(t.exact(6,a,a,0),[0,0])
        self.assertEqual(t.exact(6,a,a,3),[0,0])


if __name__=='__main__':unittest.main()
