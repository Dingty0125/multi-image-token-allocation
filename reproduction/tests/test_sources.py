"""Scope of the two scalar probe statement. All comparisons use rational arithmetic."""
from fractions import Fraction as F
from math import gcd
import unittest
from controls.curves import Head,splits

class TestSources(unittest.TestCase):
    def test_signed_observation(self):
        for n in range(3,9):
            head = Head(range(1,n+1), [3]*n, extra_mass=5,extra_sum=2)
            fit = head.fit((i,j,0) for i,j in splits(n))
            for a in range(1,n):
                for b in range(a+1,n):
                    _,m = fit.output(a,n-a,F(b,a), F(n-b,n-a))
                    _,c = fit.output(b,n-b,F(a,b), F(n-a,n-b))
                    self.assertTrue(m.keys().isdisjoint(c.keys()))
                    self.assertEqual(len(m)+len(c),2)
                    self.assertTrue(min(m.values())>0>max(c.values()))
            for i in range(n+1):
                for j in range(n+1):
                    if not (i+j):
                        continue
                    for alpha in (1,2,3):
                        _,q = fit.output(i,j,alpha,2)
                        self.assertLessEqual(sum(x>0 for x in q.values()),1)
                        self.assertLessEqual(sum(x<0 for x in q.values()),1)

    def test_individual_weights(self):
        # Linearity. Verify every coordinate of the identity on a basis.
        head = Head([1]*4,[1]*4)
        for k in range(8):
            seq = [F(k==i) for i in range(8)]
            values = seq[:4],seq[4:]
            m = head.forward(values,2,2,F(3,2),F(1,2))
            c = head.forward(values,3,1,F(2,3),2)
            r = sum(t*seq[i] for i,t in [(0,8),(1,8),(2,5),(4,1)])/22
            self.assertEqual(6*(m-c),11*r+3*head.forward(values,2,2)-14*head.forward(values,3,1))

    def test_extra_total(self):
        for ell in range(1,13):
            for count in range(1,5):
                n=ell*count
                head = Head([1]*n,[1]*n)
                obs = [(i,j,0) for w in range(ell,n+1,ell) for i,j in splits(w)]
                for extra in range(max(1,ell-1),n+1):
                    fit = head.fit(obs+[(i,j,0) for i,j in splits(extra)])
                    self.assertEqual(fit.free,gcd(ell,extra)-1)
        head = Head([1]*384,[1]*384)
        obs = [(i,j,0) for n in range(96,385,96) for i,j in splits(n)]
        for extra,free in [(287,0),(276,11),(288,95)]:
            fit = head.fit(obs+[(i,j,0) for i,j in splits(extra)])
            self.assertEqual(fit.free,free)
            for i in (144,252):
                self.assertEqual(bool(fit.output(i,288-i,2,1)[1]),extra==288)

if __name__=='__main__':
    unittest.main()
