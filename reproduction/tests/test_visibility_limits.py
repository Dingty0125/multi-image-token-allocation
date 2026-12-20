"""Checks independent of the observed numerical directions."""
from collections import Counter
from fractions import Fraction
from itertools import product
from unittest import TestCase
import numpy as np
from analysis import visibility_certificate as cert,visibility_limit as lim


class TestMaximum(TestCase):
    def test_direct_enumeration(self):
        # Negative shifts and nonsymmetric contribution distributions.
        tables=[[(2,-1),(-1,-1),(0,2)],[(1,2),(-1,-3)]]
        center=sum(x for row in tables for x,_ in row),sum(y for row in tables for _,y in row)
        paths=[list(product(a,repeat=len(a))) for a in tables]
        trials=Counter()
        for p,q in product(*paths):
            sums=tuple(sum(t) for t in zip(*(p+q)))
            trials[sums[0]-center[0],sums[1]-center[1]]+=1
        n=sum(trials.values())
        for a,b in product(range(3),repeat=2):
            gold=sum(v for (x,y),v in trials.items() if abs(x)>a and abs(y)>b)
            hit,total=cert.floor_pair(tables,a,b,99,99,scale=n)
            self.assertEqual((hit,total),(gold,n))
            for scale in (1,1000,12899):
                hit,retained=cert.floor_pair(tables,a,b,3,4,scale=scale)
                self.assertLessEqual(hit*n,gold*scale)
                self.assertGreaterEqual((hit+scale-retained)*n,gold*scale)

    def test_shift_cells(self):
        arr=np.arange(15,dtype=np.int64).reshape(3,5)
        for x,y in product(range(-5,6),repeat=2):
            out=np.ones_like(arr)
            cert.step(arr,out,x,y,7)
            plain=np.ones_like(arr)
            for (i,j),value in np.ndenumerate(arr):
                if 0<=i+x<3 and 0<=j+y<5:plain[i+x,j+y]+=7*value
            self.assertTrue(np.array_equal(plain,out))

    def test_forest(self):
        self.assertTrue(cert.forest(cert.EDGES))
        self.assertFalse(cert.forest(cert.EDGES+((3,1),)))
        # Every possible event membership pattern.
        for mask in range(2**len(lim.NAMES)):
            incident=sum((mask>>i)&(mask>>j)&1 for i,j in cert.EDGES)
            self.assertGreaterEqual(mask.bit_count()-incident,int(mask>0))

    def test_word_sums(self):
        rng=np.random.default_rng(29)
        for n in (1,7,226):
            v=rng.integers(-8,9,size=(n,7),dtype=np.int64)
            v[:,0]=-8
            v[:,-1]=8
            l,h,s=lim.pack(v)
            draws=rng.integers(0,n,size=(11,n))
            packed=np.stack([l[draws].sum(1)]*4+[h[draws].sum(1)]*3)
            self.assertTrue(np.array_equal((((packed>>s[:,None])&4095)-n*8).T,v[draws].sum(1)))

    def test_counts(self):
        x=np.array([[1,3,0,5,6],[1,2,4,5,4]])
        v=[Fraction(2,3),Fraction(4,7)]
        cuts=[Fraction(3,2),Fraction(3),Fraction(28),Fraction(54)]
        got=lim.compare_max(x,v,cuts)
        z=[max(Fraction(int(p)**2,1)/s for p,s in zip(r,v)) for r in x.T]
        for k,(a,b) in zip(cuts,got):
            self.assertEqual(a,sum(t<k for t in z))
            self.assertEqual(b,sum(t<=k for t in z))

    def test_probability_endpoints(self):
        self.assertEqual(lim.confidence(0,600)[0],0)
        self.assertEqual(lim.confidence(600,600)[1],10**9)
        for k in (0,1,87,300,599):
            a,b=lim.confidence(k,600)
            c,d=lim.confidence(600-k,600)
            self.assertEqual((a+d,b+c),(10**9,10**9))
