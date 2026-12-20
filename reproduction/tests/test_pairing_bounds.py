"""Check the exact solver using explicit matchings and conditional supplier coins."""
import unittest
from itertools import product,permutations
from math import nextafter
from fractions import Fraction as F
from random import Random
from analysis import pairing_bounds as p


def sets(active):
    """Generate distinct undirected pairings via canonicalized permutations."""
    assert len(active)<=8 and len(active)%2==0
    return sorted({tuple(sorted(tuple(sorted(t[i:i+2])) for i in range(0,len(t),2)))
                   for t in permutations(active)})


def direct(v,long,short,drop,pairs):
    n=len(long[0])
    total=[]
    for d,row in enumerate(v):
        for flips in product((0,1),repeat=len(pairs)):
            score=F(row[drop][short[d][drop]]) if drop is not None else F(0)
            for indices,t in zip(pairs,flips,strict=True):
                chosen=long[d][indices[t]]
                score+=sum(F(row[i][chosen]) for i in indices)
            total.append(score/n)
    return sum(total)/len(total)


def exhaustive(v,long,short):
    n=len(v[0])
    results=[]
    for drop in list(range(n)) if n%2 else [None]:
        matches=sets([i for i in range(n) if i!=drop])
        a=[direct(v,long,short,drop,x) for x in matches]
        results.append((min(a),max(a),sum(a)/len(a)))
    return [float(sum(t)/len(t)) for t in zip(*results)]


def two(h,opposite,own=None):
    own=own if own is not None else [1.]*len(h)
    return [[x,y,.75,.8,.875] if a==0 else [y,x,.75,.8,.875]
            for a,x,y in zip(h,own,opposite,strict=True)]


class Pairing(unittest.TestCase):
    def test_equal_summaries(self):
        h=[0,0,0,1]
        for other,expected in [([.5,.5,.5,0],(.8125,.8125)),([0,.5,1,0],(.75,.875))]:
            row=two(h,other)
            result,gaps,proof=p.solve([row],[h],[h],True)
            self.assertEqual(sum(row[i][h[i]] for i in range(4))/4,1.)
            self.assertEqual(sum(row[i][h[j]] for i in range(4) for j in range(4) if i!=j)/12,.625)
            self.assertEqual(sum(sum(x[:2]) for x in row)/8,.6875)
            self.assertEqual(result['uniform'],.8125)
            self.assertEqual((result['lower'],result['upper']),expected)
            self.assertEqual(gaps['lower-balanced']<0,other[0]==0)
            self.assertEqual(len(proof),1)

    def test_marginal_fairness_is_inadequate(self):
        h=[0,0,1,1]
        row=two(h,[0,1,0,1],[1,0,1,0])
        v,_,_=p.solve([row],[h],[h],True)
        self.assertEqual((v['lower'],v['upper']),(.5,.5))
        # Supplier appears first. The two realized pairing laws are equally likely.
        laws=(((1,2),(3,0)),((0,1),(2,3)))
        self.assertEqual(sorted(t[0] for w in laws for t in w),list(range(4)))
        self.assertEqual(sum(row[k][h[i]] for w in laws for i,j in w for k in (i,j))/8,.25)

    def test_tightness(self):
        for h in ([0,0,1,1],[1,0,1,0]):
            r=two(h,[0.]*4)
            values,gaps,proof=p.solve([r],[h],[h],True)
            self.assertEqual(values['width'],.5)
            self.assertEqual(values['lower'],.5)
            self.assertEqual(values['upper'],1.)
            self.assertEqual(values['discard'],.875)
            self.assertEqual(2*values['uniform'],1.+1/3)

    def test_odd_and_more_slots(self):
        rng=Random(911)
        for n,m,d in product(range(1,8),(2,3),(1,2)):
            x=[[[rng.choice([0.,.5,1.,.51,.875]) for _ in range(m+3)] for _ in range(n)] for _ in range(d)]
            h,s=([[rng.randrange(m) for _ in range(n)] for _ in range(d)] for _ in range(2))
            result,gaps,proof=p.solve(x,h,s,True)
            self.assertEqual([result[k] for k in ('lower','upper','uniform')],exhaustive(x,h,s))
            self.assertLessEqual(result['width'],(n-n%2)/(2*n))
            if n<=3:self.assertEqual(result['width'],0)
            for k in p.ENDPOINTS:
                achieved=[direct(x,h,s,t['singleton'],t[k]) for t in proof]
                self.assertEqual(result[k],float(sum(achieved)/len(achieved)))

    def test_opposing_orders(self):
        h=[0,0,1,1]
        active=two(h,[0.]*4)
        oppose=two(h,[1.]*4,[0.]*4)
        r,_,_=p.solve([active,oppose],[h,h],[h,h],True)
        self.assertEqual(r['width'],0.)
        for v in [active,oppose]:
            self.assertEqual(p.solve([v],[h],[h])[0]['width'],.5)
        self.assertEqual([r[k] for k in p.FIXED],[.5,.5,.5])

    def test_signed_and_tied(self):
        for n in range(1,18):
            for k in range(n+1):
                h=[0]*k+[1]*(n-k)
                values=two(h,[.25*(i%5) for i in range(n)],[.25*(i%3) for i in range(n)])
                res=p.solve([values],[h],[h],True)
                self.assertEqual(res,p.solve([values],[h],[h],True))
                if k in (0,n):self.assertEqual(res[0]['width'],0.)
        h=[0,0,1,1]
        x=two(h,[1.]*4)
        r,_,w=p.solve([x],[h],[h],True)
        self.assertEqual(w[0]['lower'],[[0,1],[2,3]])
        x=two(h,[nextafter(1.,0.)]+[1.]*3)
        r,_,w=p.solve([x],[h],[h],True)
        self.assertGreater(r['width'],0.)
        self.assertNotEqual(w[0]['lower'],w[0]['upper'])
        self.assertEqual(r['lower'],r['upper'])

    def test_malformed(self):
        h=[0,1]
        r=two(h,[0.,0.])
        for a,b,c in [([r],[[0,2]],[h]),([r],[h],[[False,1]]),([r],[h],[[0]]),
                      ([[r[0],r[1][:-1]]],[h],[h]),([r],[],[h])]:
            with self.assertRaises(AssertionError):p.solve(a,b,c)
        for v in (float('inf'),float('nan'),-1.e-20,1.001):
            r[0][0]=v
            with self.assertRaises(AssertionError):p.solve([r],[h],[h])


if __name__=='__main__':unittest.main()
