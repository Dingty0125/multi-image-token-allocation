"""Independent checks by enumerating permutations, kept sets and all binary transpositions."""
import unittest
from itertools import combinations,product,permutations
from math import factorial
import random
from analysis import coverage_histories as c


def distances(d,p):
    return tuple(sorted(min(row[i] for i in p) for row in d))


def partial(d,pre,order):
    return [distances(d,pre+order[:j]) for j in range(len(order)+1)]


def exhaustive(d,first):
    seq,blocks=c.solve(d,first)
    history=[distances(d,seq[:j]) for j in range(1,len(d)+1)]
    for j,x in enumerate(seq[1:],1):
        assert min(d[x][y] for y in seq[:j])==history[j-1][-1]
    drop=0
    for b in blocks:
        pre=seq[:b.start]
        q=b.points
        m=len(q)
        if m>8:raise ValueError('tiny cases only')
        base=partial(d,pre,q)
        exact={k:set() for k in range(m+1)}
        count=0
        for perm in permutations(q):
            alt=partial(d,pre,perm)
            assert [x[-1] for x in base]==[x[-1] for x in alt]
            if alt==base:
                count+=1
                for i in range(m+1):exact[i].add(frozenset(perm[:i]))
        assert count==b.orders
        drop+=int(count<factorial(m))
        sets=[set(u) for j in range(m+1) for u in combinations(q,j)]
        for i,j in combinations(range(m),2):
            x,y=q[i],q[j]
            same=all(distances(d,pre+tuple(z))==distances(d,pre+tuple((z-{x})|{y}))
                     for z in sets if x in z and y not in z)
            assert same==any(i in g and j in g for g in b.groups)
        weights=[(17*x+9)%7-5 for x in range(len(seq))]
        for k,answers in exact.items():
            assert len(answers)==b.count(k)
            alt=b.choose(k,weights)
            assert set(alt)==set(q) and partial(d,pre,alt)==base
            assert sum(weights[j] for j in alt[:k])==max(sum(weights[j] for j in a) for a in answers)
    return drop


class TestHistories(unittest.TestCase):
    def test_all_four(self):
        s=0
        for a in product((1,2,3),repeat=6):
            d=[[0]*4 for _ in range(4)]
            for (i,j),v in zip(combinations(range(4),2),a,strict=True):d[i][j]=d[j][i]=v
            s+=exhaustive(d,0)
        self.assertGreater(s,0)

    def test_grids_and_random(self):
        for h,w in [(1,2),(1,8),(2,3),(3,3),(3,4),(4,3),(4,2)]:
            exhaustive(*c.grid(h,w))
        r=random.Random(261217)
        for n in range(5,9):
            for _ in range(25):
                d=[[0]*n for _ in range(n)]
                for i,j in combinations(range(n),2):d[i][j]=d[j][i]=r.randrange(1,5)
                exhaustive(d,r.randrange(n))

    def test_all_tied(self):
        for n in (3,8,17):
            d=[[int(i!=j) for j in range(n)] for i in range(n)]
            seq,blocks=c.solve(d,n-1)
            self.assertEqual(seq,(n-1,*range(n-1)))
            self.assertEqual(len(blocks),1)
            a=blocks[0]
            self.assertEqual(a.orders,factorial(n-1))
            self.assertEqual(a.reached,n)

    def test_paths(self):
        d,p=c.grid(24,16)
        original,blocks=c.solve(d,p)
        baseline=list(c.traversal(d,p,original))
        for k,expected in [(48,3),(84,78931952),(96,1115088485610)]:
            b=next(t for t in blocks if t.start<k<=t.start+len(t.points))
            self.assertEqual(b.count(k-b.start),expected)
            alt=b.choose(k-b.start,[-int(x in original[:k]) for x in range(len(d))])
            test=original[:b.start]+alt+original[b.start+len(b.points):]
            self.assertNotEqual(set(original[:k]),set(test[:k]))
            self.assertEqual([t[1:] for t in c.traversal(d,p,test)],[t[1:] for t in baseline])
        self.assertTrue(any(b.reached>sum(map(len,b.levels)) for b in blocks))

    def test_non_grid(self):
        d=[[0,3,1],[3,0,3],[1,3,0]]
        with self.assertRaises(ValueError):c.solve(d,0,[0,2,1])
        with self.assertRaises(ValueError):c.solve(d,0,[0,1,1])
        with self.assertRaises(ValueError):c.solve(d,0,[1,0,2])
        with self.assertRaises(ValueError):c.solve([[0,1],[2,0]],1)
        with self.assertRaises(ValueError):c.grid(1,1)
