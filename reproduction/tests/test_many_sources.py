"""Independent row-space checks for ordinary complete, bounded allocation grids."""
from fractions import Fraction as F
from itertools import product
import random
import unittest
from controls.sources import Grid,design,feasible,recover,few_triples,recover_few


def eliminate(rows):
    pivots={}
    for z in rows:
        tmp=list(map(F,z))
        for i in range(len(tmp)):
            v=tmp[i]
            if not v:
                continue
            if i in pivots:
                tmp=[x-v*y for x,y in zip(tmp,pivots[i])]
            else:
                pivots[i]=[x/v for x in tmp]
                break
    return len(pivots)


def vector(lengths,k,w):
    return [q if j<t else 0 for n,t,q in zip(lengths,k,w) for j in range(n)]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


class OrdinaryTests(unittest.TestCase):
    def test_inversion(self):
        rng=random.Random(261217)
        for s,k in product(range(3,7),(1,2,3,6,10)):
            rows=design(s,k)
            x=[tuple(F(rng.randint(-500,500),rng.randint(1,7)) for _ in range(k)) for _ in range(s)]
            mass=[[rng.randint(1,41) for _ in range(k)] for _ in range(s)]
            def total(v,t):
                return sum(sum(u[:a]) for a,u in zip(t,v,strict=True))
            numerators={}
            for t in rows:
                z=total(mass,t)+3
                scalar=(total(x,t)-11)/z
                numerators[t]=z*scalar+11
            self.assertEqual(len(numerators),s*k)
            self.assertEqual(recover(s,k,numerators),tuple(x))
            if k<4:
                self.assertEqual(eliminate([vector([k]*s,t,[1]*s) for t in rows]),s*k)
        with self.assertRaises(ValueError):
            design(2,3)
        with self.assertRaises(ValueError):
            recover(3,3,{})

    def test_minimum_triples(self):
        rng=random.Random(9173)
        for s,k in product((3,4,7),(1,2,3,4,5,6,7,8,25,288)):
            table=tuple(tuple(F(rng.randint(-100,101),rng.randint(1,9)) for j in range(k)) for t in range(s))
            from itertools import accumulate
            sums=[list(accumulate(seq,initial=F(0))) for seq in table]
            obs={q:sum(seq[j] for seq,j in zip(sums,q)) for q in few_triples(s,k)}
            self.assertEqual(recover_few(s,k,obs),table)
            if s<=4 and k<=8:
                all_pairs=set()
                for i in range(s):
                    for j in range(i):
                        for a in range(k+1):
                            t=[0]*s
                            t[i],t[j]=a,k-a
                            all_pairs.add(tuple(t))
                triples=[r for r in obs if sum(n>0 for n in r)==3]
                def rank(rows):
                    return eliminate([vector((k,)*s,r,(1,)*s) for r in rows])
                self.assertEqual(len(triples),(k-1)//2)
                self.assertEqual(rank(all_pairs),s*k-len(triples))
                self.assertEqual(rank(obs),s*k)
                self.assertEqual(rank(list(all_pairs)+triples),s*k)

    def test_rank(self):
        bounds=[(0,1),(0,2),(1,1),(1,2)]
        for states in product(bounds,repeat=3):
            l,u=zip(*states)
            for k in range(1,sum(u)+1):
                allocations=[r for r in product(*(range(a,b+1) for a,b in states)) if sum(r)==k]
                if not allocations:
                    continue
                lo,hi=feasible(l,u,k)
                self.assertEqual(lo,tuple(map(min,zip(*allocations))))
                self.assertEqual(hi,tuple(map(max,zip(*allocations))))
                if sum(a<b for a,b in zip(lo,hi))<3 and k-sum(lo)!=1:
                    with self.assertRaises(ValueError):Grid(l,u,k)
                    continue
                grid=Grid(l,u,k)
                raw=[vector(hi,r,[1]*3) for r in allocations]
                self.assertEqual(eliminate(raw),grid.rank)
                for positions in allocations:
                    # Hold the nominal amount constant. Increase some weights, decrease others.
                    scale=F(k,sum(n*(i+1) for i,n in enumerate(positions)))
                    weights=[scale*(i+1) for i in range(3)]
                    test=vector(hi,positions,weights)
                    coeff=grid.coefficients(positions,weights)
                    self.assertEqual(eliminate(raw+[test]),grid.rank+int(any(coeff)))
                    free=[F(i+1) if lo[i] else F(0) for i in range(3)]
                    move=sum(grid.perturb(free),())
                    self.assertEqual(dot(move,test),dot(free,coeff))
                    self.assertTrue(all(dot(move,row)==0 for row in raw))

    def test_single_exchange(self):
        g=Grid((1,1,0),(2,2,0),3)
        self.assertEqual(g.rank,2)
        self.assertEqual(g.coefficients((1,2,0),(2,F(1,2),1)),(1,F(-1,2),0))
        with self.assertRaises(ValueError):
            Grid((0,0,0),(2,2,0),2)

    def test_mixed(self):
        # Four sources with one mandatory fixed count and three variable counts.
        g=Grid((0,0,0,1),(2,3,4,1),4)
        self.assertEqual(g.hi,(2,3,3,1))
        self.assertEqual(g.fixed,1)
        self.assertFalse(any(g.coefficients([1,1,1,1],[2,1,0,1])))
        self.assertTrue(any(g.coefficients([1,1,1,1],[2,1,1,0])))
        p=g.perturb((0,0,0,5))
        self.assertEqual(p[-1],(F(15,4),))
        k=(2,0,1,1)
        w=(3,2,5,0)
        self.assertEqual(dot(sum(p,()),vector(g.hi,k,w))/7,
                         dot((0,0,0,5),g.coefficients(k,w,7)))
        with self.assertRaises(ValueError):
            g.perturb((0,1,0,0))
        with self.assertRaises(ValueError):
            g.coefficients((1,1,2,0),w)

if __name__=='__main__':unittest.main()
