"""Finite-test checks on synthetic fixed tables and exact rational certificates."""
from fractions import Fraction
from itertools import combinations_with_replacement,permutations,product
import unittest
from controls.paired_sign import SignAudit,audit
try:
    import numpy as np
    from analysis import sampled_audit as replay
except ModuleNotFoundError:np=None


class StreamingTest(unittest.TestCase):
    def test_grade_binding(self):
        import gzip,json
        from analysis import pair_identity as identity
        k='rktrain7'
        p=identity.DATA.parent/'receipts'/(k+'.json.gz')
        obj=json.loads(gzip.decompress(p.read_bytes()))
        identity.verify(obj)
        rows=obj['examples']

        def swap(a,b):
            for i in range(8):
                x,y=8*a+i,8*b+i
                rows[x],rows[y]=rows[y],rows[x]
                rows[x]['group'],rows[y]['group']=a,b
        swap(0,126)
        with self.assertRaises(AssertionError):identity.identifiers(obj)
        swap(0,126)
        labels=identity.identifiers(obj)
        pat=lambda k:[v[1:] for v in labels[8*k:8*k+8]]
        k=next(i for i in range(1,186) if pat(i)==pat(0))
        swap(0,k)
        self.assertEqual(labels,identity.identifiers(obj))
        with self.assertRaises(ValueError):identity.verify(obj)

    def test_boundaries(self):
        test=SignAudit(4,1)
        self.assertEqual(test.threshold,320)
        self.assertIsNone(test.observe(1))
        self.assertIsNone(test.observe(1))  # two remaining losses can still tie
        self.assertIsNone(test.observe(-1))
        self.assertEqual(test.observe(-1).sign,0)
        with self.assertRaises(RuntimeError):test.observe(0)
        with self.assertRaises(ValueError):SignAudit(0)
        with self.assertRaises(ValueError):SignAudit(2).observe(-9)
        with self.assertRaises(ValueError):SignAudit(2).observe(.5)
        with self.assertRaises(ValueError):SignAudit(2,risk=.05)

    def test_uniform_endpoint(self):
        for sign in (-1,1):
            q=SignAudit(90)
            self.assertEqual(q.mixture(sign),1)
            self.assertIsNone(q.observe(8*sign))
            self.assertEqual(q.mixture(sign),Fraction(3,2))
            while q.decision is None:q.observe(8*sign)
            self.assertEqual(q.decision.reason,'bet')
            self.assertEqual(q.decision.sign,sign)
            self.assertLess(q.decision.groups,25)

    def test_safe_exact(self):
        for size in range(1,6):
            for seq in product((-1,0,1),repeat=size):
                t=SignAudit(size,1)
                for x in seq:
                    z=t.observe(x)
                    if z:break
                self.assertEqual(z.sign,(sum(seq)>0)-(sum(seq)<0))
                self.assertNotEqual(z.reason,'bet')
                if z.reason=='exact':
                    self.assertGreater(abs(sum(seq[:z.groups])),size-z.groups)
                if z.groups>1:
                    self.assertLessEqual(abs(sum(seq[:z.groups-1])),size-z.groups+1)

    def test_null(self):
        # Check all possible ordered draws for each 5-element ternary population.
        # Larger nominal risk here exercises crossings on small tables.
        any_early=False
        for table in combinations_with_replacement((-1,0,1),5):
            ways=set(permutations(table))
            err=0
            for seq in ways:
                q=SignAudit(5,1,1,Fraction(2,3))
                for x in seq:
                    if q.observe(x):break
                s=q.decision.sign
                any_early|=q.decision.reason=='bet'
                err+=int(s!=0 and sum(seq)*s<=0)
            self.assertLessEqual(Fraction(err,len(ways)),Fraction(2,3))
        self.assertTrue(any_early)

    def test_callback(self):
        q=[]
        def read(i,k):
            q.append((i,k))
            return 0 if k=='A' else -8
        r,log=audit(range(31),'AB',read)
        self.assertEqual((r['A'].sign,r['B'].sign),(0,-1))
        self.assertEqual(len(q),31+r['B'].groups)
        self.assertEqual(len(set(q)),len(q))
        self.assertEqual(len(log),31)
        with self.assertRaises(ValueError):audit([1,1],['A'],read)


@unittest.skipIf(np is None,'NumPy needed for vectorized replay')
class ReplayTest(unittest.TestCase):
    def test_crosscheck(self):
        rng=np.random.default_rng(381)
        x=rng.integers(-8,9,size=(32,7),dtype=np.int16)
        x[:,0]=0
        x[:,1]=8
        x[:,2]=-8
        order=replay.new_orders(32,31,17)
        for cut in [320,18]:
            stop,sign,det=replay.vector(x[order],cut)
            for i,row in enumerate(order):
                cert=replay.exact(x,row,cut)
                for j,r in enumerate(cert):
                    self.assertEqual((r['groups'],r['sign'],r['safe']),(stop[i,j],sign[i,j],det[i,j]))

    def test_near_threshold(self):
        from unittest.mock import patch
        x=np.full((2,72,2),8,dtype=np.int16)
        x[:,1::2,0]=-8
        x[1]*=-1
        expected=replay.vector(x)
        with patch.object(replay,'GUARD',np.inf),patch.object(replay,'exact',wraps=replay.exact) as exact:
            result=replay.vector(x)
            self.assertEqual(exact.call_count,4)
        for a,b in zip(result,expected,strict=True):
            np.testing.assert_array_equal(a,b)

    def test_batched_permutation(self):
        x=np.array([[8,4],[3,-5],[1,2],[6,-8]],np.int16)
        a=replay.simulate(x,41,99,9)
        b=replay.simulate(x,41,99,7)
        for k in range(3):np.testing.assert_array_equal(a[k],b[k])
        self.assertEqual(a[3],b[3])
        self.assertEqual(replay.depths(np.array([1,2,3,4]),4)['median'],2)


if __name__=='__main__':unittest.main()

