"""Independent tiny-instance checks by threshold integration and permutation."""
from collections import Counter
from fractions import Fraction as F
from io import StringIO
from itertools import permutations,product
import random
import unittest
import overlap_audit as a


def row_score(x,y):
    # Integrate the step function directly, without using f or a score difference formula.
    stops = sorted(set([0,1,*x,*y]))
    s = F(0)
    for l,r in zip(stops,stops[1:]):
        b,m,c,o = [int(z>=r) for z in x]
        b1,m1,c1,o1 = [int(z>=r) for z in y]
        if o>b and o1>b1:
            s += (r-l)*(m1-c1-m+c)
    return s


def brute(x,y):
    def bo(i,j):return x[i][0],x[i][3],y[j][0],y[j][3]
    t = range(len(x))
    target = Counter(bo(i,i) for i in t)
    cost = [[row_score(v,w) for w in y] for v in x]
    vals = []
    linked = []
    for p in permutations(t):
        s = sum(cost[i][p[i]] for i in t)
        vals.append(s)
        if Counter(bo(i,p[i]) for i in t) == target:
            linked.append(s)
    return tuple((min(v),max(v)) for v in (vals,linked))


class Bounds(unittest.TestCase):
    def test_whole_rows_must_stay_together(self):
        # Matching separately below and above 1/2 would spuriously give [-1/2,0].
        x = [(0,F(1,2),0,1),(0,1,F(1,2),1)]
        y = [(0,0,0,1),(0,0,0,0)]
        for limits in a.one_group(x,y,"full")[1],a.one_group(y,x,"full")[1]:
            self.assertNotEqual(limits["U"],limits["A"])
        self.assertEqual(a.one_group(x,y,"full")[1]["U"],(F(-1,4),F(-1,4)))
        self.assertEqual(a.one_group(y,x,"full")[1]["U"],(F(1,4),F(1,4)))

    def test_exhaustive_matching(self):
        rng = random.Random(343)
        for unit in (1,4,7):
            grid = list(product(*(range(unit+1) for _ in range(4))))
            for n in range(1,7):
                for k in range(20):
                    x,y = (rng.choices(grid,k=n) for _ in range(2))
                    # Put repeated B,O strata and genuine fractional gains in some cases.
                    if k%2:
                        x = [(0,m,c,unit) if j%3 else (b,m,c,o)
                             for j,(b,m,c,o) in enumerate(x)]
                        y = [(0,m,c,o) for b,m,c,o in y]
                    u,p = brute(x,y)
                    self.assertEqual(a.unlinked(x,y),u)
                    self.assertEqual(a.anchored(x,y),p)
                    if unit==1:
                        self.assertEqual(a.binary_bounds(x,y),u)
                        self.assertEqual(a.binary_bounds(x,y,sum(a.common(i,j)
                                              for i,j in zip(x,y,strict=True))),p)

    def test_binary_pairs(self):
        # Only five distinct labels affect a binary match.
        kinds = [(1,0,0,1),(0,0,0,1),(0,0,1,1),(0,1,0,1),(0,1,1,1)]
        for x,y in product(product(kinds,repeat=2),repeat=2):
            c = sum(a.common(i,j) for i,j in zip(x,y,strict=True))
            u,p = brute(x,y)
            self.assertEqual((a.binary_bounds(x,y),a.binary_bounds(x,y,c)),(u,p))

    def test_ordinary_assignment(self):
        rng = random.Random(344)
        for n in range(1,8):
            for _ in range(9):
                c = [[rng.randrange(-3,4) for _ in range(n)] for _ in range(n)]
                answer = [sum(c[i][j] for i,j in enumerate(p)) for p in permutations(range(n))]
                self.assertEqual(a.extrema(c),(min(answer),max(answer)))

    def test_unequal_groups_and_permutations(self):
        z = "group,request,width,B,M,C,O\nx,A,1,0,0,1,1\nx,A,2,0,1,0,1\n"
        z += "y,A,1,0,0,0,1\ny,B,1,0,0,0,0\ny,A,2,0,1,0,1\ny,B,2,0,0,0,0\n"
        values,mode = a.csv_rows(StringIO(z))
        rows = list(values)
        y = a.audit(rows,mode)
        self.assertEqual(y,a.audit(reversed(rows)))
        self.assertEqual(y["delta"],F(5,4))
        u = y["releases"]
        self.assertEqual(u["U"]["S"],(1,F(5,4)))
        self.assertEqual(u["P"]["S"],(F(5,4),F(5,4)))
        self.assertEqual(u["P"],{**u["L"],"information":a.MEANING["P"]})
        bo = a.audit(*a.csv_rows(StringIO(z.replace("request","bo_request"))))
        self.assertEqual(bo["releases"],{k:u[k] for k in "QAUP"})
        none = a.audit([(g,None,w,*s) for g,_,w,*s in rows],"none")
        self.assertEqual(none["releases"],{k:u[k] for k in "QAU"})
        self.assertNotIn("overlap",none)

    def test_inputs_and_exact_sign(self):
        z = "group,width,B,M,C,O\nt,1,0,0.001,0,1\nt,2,0,0.001000000000000001,0,1\n"
        r = a.audit(*a.csv_rows(StringIO(z)))
        self.assertEqual(r["delta"],F(1,10**18))
        self.assertEqual(r["releases"]["U"]["direction_S"],"+")
        for bad in ["-1","NAN","inf","2","",False,None]:
            with self.assertRaises(ValueError):a.grade(bad)
        for bad in [z+"t,1,0,1,1,1\n",z+"t,3,0,1,1,1\n",z.replace("group","width"),
                    z.replace("t,1","a,1"),z.replace("t,1","t,-1"),z.replace("0,1\n","0,\n"),
                    z.replace("0,1\n","0,1,1\n"),z.replace(",width",",request,width")]:
            with self.assertRaises(ValueError):a.audit(*a.csv_rows(StringIO(bad)))
        row = ("x","k",1,0,1,1,0)
        for bad in [[],[row],[row,row],[row,("x","l",2,1,0,1,0)]]:
            with self.assertRaises(ValueError):a.audit(bad)


if __name__=="__main__":
    unittest.main()
