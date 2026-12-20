"""Blind spots, local laws and direct checks of range certificates."""
from fractions import Fraction as F
from itertools import combinations,permutations,product
from random import Random
import unittest
from analysis import order_effects as q


def artificial(own,other):
    label = [0,0,1,1]
    table = [[own[j] if label[i]==label[j] else other[j] for j in range(4)] for i in range(4)]
    return table,q.analyze(table,own)


def circulation_brute(g):
    n = len(g)
    edges = list(combinations(range(n),2))
    best = 0
    for entries in product((-1,0,1),repeat=len(edges)):
        sums = [0]*n
        for (i,j),x in zip(edges,entries):
            sums[i] += x
            sums[j] -= x
        if any(sums):
            continue
        best = max(best,sum((g[i][j]-g[j][i])*x for (i,j),x in zip(edges,entries)))
    return F(best,n*(n-1))


class CheckLaws(unittest.TestCase):
    def test_blind_spots(self):
        own = [1,0,1,0]
        g,r = artificial(own,[0,1,0,1])
        _,fixed = artificial(own,own)
        self.assertEqual(r['C'],fixed['C'])
        for t in (r,fixed):
            self.assertEqual(t['second']['Uniform'],F(1,2))
            self.assertEqual(t['projection']['four'],0)
        self.assertEqual(fixed['projection']['triangle'],0)
        self.assertGreater(r['projection']['triangle'],0)
        x = [[1 if j==(i+1)%4 else -1 if i==(j+1)%4 else 0 for j in range(4)] for i in range(4)]
        for sign in [-1,1]:
            p = q.check_matrix([[F(1+sign*x[i][j],12) if i!=j else F() for j in range(4)] for i in range(4)])
            y = (r['C']+sum(g[i][j]*p[i][j] for i,j in permutations(range(4),2)))/2
            self.assertEqual(y,F(3-sign,6))
            self.assertEqual(sum(p[i][j] for i in (0,1) for j in (2,3)),F(1,3))
        _,fair = artificial([1]*4,[0]*4)
        self.assertEqual(fair['projection']['triangle'],0)
        self.assertGreater(fair['projection']['four'],0)
        self.assertEqual(fair['levels']['Max'],1)
        self.assertEqual(fair['levels']['Min'],F(1,2))

    def test_directed_sign(self):
        g = [[None,1,0],[0,None,1],[1,0,None]]
        r = q.analyze(g,[0]*3)
        self.assertEqual(r['reverse']['direction'][0][1],1)
        self.assertEqual(r['projection']['triangle'],F(1,4))
        self.assertEqual(r['levels']['High'],F(1,2))
        self.assertEqual(r['levels']['Low'],0)
        self.assertEqual(r['projection']['four'],0)
        self.assertEqual(r['projection']['order']['positive'],1)

    def test_price_and_enumeration(self):
        rng = Random(1571)
        for n in range(2,10):
            for trial in range(5):
                g = [[rng.randrange(-5,6) for _ in range(n)] for _ in range(n)]
                if trial==4:
                    g = [[i-2*j for j in range(n)] for i in range(n)]
                r = q.analyze(g,[0]*n)
                if n<=4 or (trial==0 and n==5):
                    self.assertEqual(circulation_brute(g),r['reverse']['difference'])
                if n<=7:
                    entries = [sum(g[i][p[i]] for i in range(n)) for p in permutations(range(n))
                               if all(k!=v for k,v in enumerate(p))]
                    self.assertEqual(r['second']['Min']*n,min(entries))
                    self.assertEqual(r['second']['Max']*n,max(entries))
                if trial==4:
                    self.assertEqual(r['levels']['Min'],r['levels']['Max'])
                if n%2==0:
                    self.assertTrue(all(row.count(0)>=2 for row in r['reverse']['direction']))

    def test_offset_and_rounding(self):
        g = [[(i+j*j)%7/33 for j in range(8)] for i in range(8)]
        gr = [[F(z)+i-3*j for j,z in enumerate(row)] for i,row in enumerate(g)]
        x,y = (q.analyze(t,[.7]*8) for t in (g,gr))
        self.assertEqual(x['projection'],y['projection'])
        z = [[(F(g[i][j])+F(g[j][i]))/2 for j in range(8)] for i in range(8)]
        self.assertEqual(q.analyze(z,[0]*8)['projection']['triangle'],0)
        tiny = [[0,1.e-25,0],[0,0,0],[0,0,0]]
        self.assertGreater(q.analyze(tiny,[0]*3)['projection']['triangle'],0)

    def test_binary(self):
        self.assertTrue(q.binary([0,0,1],[.5,1.,.5],[0,.5,.8]))
        self.assertTrue(q.binary([0,0,0],[.5,1.,.5],[.2,.5,.8]))
        self.assertFalse(q.binary([0,0,1],[.5,1.,.5],[.2,.5,.8]))
        self.assertTrue(q.binary([1,0],[0,1],[1,0]))

    def test_shapes(self):
        for g in ([],[[0]],[[0,1],[1]],[[0,float('nan')],[1,0]],[[0,1],[1,float('inf')]]):
            with self.assertRaises(ValueError):
                q.analyze(g,[0]*len(g))
        with self.assertRaises(ValueError):
            q.analyze([[0,1],[0,1]],[1])


if __name__=='__main__':
    unittest.main()
