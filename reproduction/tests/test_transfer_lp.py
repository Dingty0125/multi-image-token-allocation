"""Exact tests with and without the optional numerical solver."""
from copy import deepcopy
from fractions import Fraction as F
import importlib.util
from itertools import product
from random import Random
import unittest
from analysis import transfer_lp as a

needs=unittest.skipUnless(importlib.util.find_spec('scipy'),'optional LP search')


class Rational(unittest.TestCase):
    def test_permuted_pivots(self):
        u=a.System(3)
        self.assertTrue(u.add([0,1,2],4))
        self.assertFalse(u.add([0,2,4],8))
        self.assertIsNone(u.solution())
        self.assertTrue(u.add([1,3,5],15))
        self.assertTrue(u.add([2,0,3],26))
        x,y,z=u.solution()
        self.assertEqual([y+2*z,x+3*y+5*z,2*x+3*z],[4,15,26])

    def test_arbitrary_dual(self):
        r=[[((1,),(-2,1)),((0,),(3,4))]]
        with self.assertRaises(AssertionError):
            a.dual(r,[F(-1)],[F(1),F(0)])
        with self.assertRaises(AssertionError):
            a.dual(r,[F(0)],[F(1),F(1)])
        self.assertEqual(a.dual(r,[F(7)],[F(1,2),F(1,2)]),F(-15,2))

    def test_invalid_primal(self):
        r=[[((1,),(-2,1)),((-1,),(3,4))]]
        for base,extras in [((1,),()),((0,),((0,0,F(1,2)),)),
                            ((0,),((0,1,F(3,4)),)),((0,),((0,1,F(1,2)),(0,1,F(1,4))))]:
            with self.assertRaises(AssertionError):
                a.certify(r,base,extras,(F(),),(F(1),F()))

    def test_opposed(self):
        r=[[((),(1,-1)),((),(-1,1))]]
        z=a.certify(r,(0,),((0,1,F(1,2)),),(),(F(1,2),F(1,2)))
        self.assertTrue(z['exact'])
        self.assertEqual(z['lower'],'0')
        self.assertEqual(z['roundings']['best'],'1')
        self.assertEqual(z['roundings']['nonpositive'],0)

    @needs
    def test_solve_opposed(self):
        r=[[((),(1,-1)),((),(-1,1))]]
        z=a.solve(r,[1])
        a.verify(r,z)
        self.assertEqual(z['audit']['lower'],'0')
        self.assertTrue(z['audit']['exact'])
        self.assertEqual(z['extras'],[[0,1,'1/2']])
        forged=deepcopy(z)
        forged['audit']['roundings']['nonpositive']=1
        with self.assertRaises(AssertionError):a.verify(r,forged)

    @needs
    def test_sign_and_price(self):
        # The optimal mixture uses 1/3 of the second action. No rational tolerances.
        r=[[((1,),(-1,)),((-2,),(-7,))]]
        z=a.solve(r,[0])
        anchor,extra,y,weights=a.verify(r,z)
        self.assertEqual(z['audit']['lower'],'-3')
        self.assertEqual(z['audit']['roundings']['best'],'-1')
        self.assertTrue(z['audit']['exact'])
        self.assertEqual(y,(F(2),))
        self.assertEqual(extra,((0,1,F(1,3)),))

    @needs
    def test_minimum_all(self):
        # Separate per-cell counterexamples are incompatible.
        r=[[((0,),(-1,3)),((0,),(3,-1))]]
        z=a.solve(r,[0])
        a.verify(r,z)
        self.assertEqual(z['audit']['lower'],'1')
        self.assertTrue(z['audit']['exact'])

    @needs
    def test_random_small(self):
        rng=Random(31928)
        for k,m,n,j in product(range(3),range(1,4),range(1,4),(2,3)):
            rows=[[((0,)*k if t==0 else tuple(rng.randrange(-3,4) for _ in range(k)),
                    tuple(rng.randrange(-4,5) for _ in range(m))) for t in range(j)] for _ in range(n)]
            z=a.solve(rows,[0]*n)
            anchor,extras,y,weights=a.verify(rows,z)
            q=z['audit']
            self.assertTrue(q['exact'],(rows,z))
            opt=F(q['upper'])
            allowed=[]
            for x in product(range(j),repeat=n):
                b,d=a.total_at(rows,x)
                if any(s<0 for s in b):continue
                self.assertGreaterEqual(max(d),opt)
                if all(t==anchor[i] or any(i==l and t==s for l,s,_ in extras)
                       for i,t in enumerate(x)):
                    allowed.append(max(d))
            self.assertEqual(q['roundings']['feasible'],len(allowed))
            self.assertEqual(q['roundings']['negative'],sum(x<0 for x in allowed))
            self.assertEqual(q['roundings']['best'],str(min(allowed)) if allowed else None)
