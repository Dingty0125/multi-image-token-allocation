"""Toy and linkage checks for the retrospective visibility analysis."""
from collections import Counter
from itertools import product,combinations
from fractions import Fraction
from unittest import TestCase
import numpy as np
from analysis import visibility as v


class TestCues(TestCase):
    def test_classes(self):
        self.assertEqual([v.aligned(a+b) for a in "YNU" for b in "YNU"],
                         ["YY","YN","U","NY","NN","U","U","U","U"])
        for s in ("Y","YXY","YQ","AA"):
            with self.assertRaises(AssertionError):v.aligned(s)

    def test_joint_flag_bounds(self):
        one=(0,1,0,1,0,0,0,1)
        self.assertEqual(v.signed(one),(1,1,1,1,1,1,-1))
        for y in (one,tuple(reversed(one))):
            for flags in ((1,)*8,(0,)*8,(1,0,1,0,1,1,0,0),(0,0,0,0,0,0,0,1)):
                allowed=[]
                for z in product((0,1),repeat=8):
                    if any(not f and a!=b for a,b,f in zip(y,z,flags)):continue
                    b,m,_,p,c,r,q,o=z
                    d=int(not b and o)
                    allowed.append((d*(p-c),d*(m-q),m-c,d*(m-c),m-r,d*(m-r),r-o))
                self.assertEqual(v.extremes(y,flags),
                                 tuple((min(a),max(a)) for a in zip(*allowed)))

    def test_whole_cue_deletion(self):
        for scores in product((-2,-1,0,1,2),repeat=4):
            least=min(k for k in range(5) if any(sum(a)>=sum(scores)
                      for a in combinations(scores,k)))
            self.assertEqual(v.delete_count(scores),least)

    def test_readmission(self):
        cases=[(-2,-3,-1),(-2,-2,-1),(2,-1,3),(1,1,4),(-1,-2,0)]
        for keep in product((False,True),repeat=5):
            rows=[dict(both=Counter(X=x,X_lo=a,X_hi=b),
                  masks=["all","both" if k else "removed"]) for k,(x,a,b) in zip(keep,cases)]
            got=v.sensitivity(rows,"X")
            patterns=[r for r in product((0,1),repeat=5) if all(j>=k for j,k in zip(r,keep))]
            def calc(j):return [sum(x[j]*n for x,n in zip(cases,p)) for p in patterns]
            self.assertEqual(got["readmit"],[min(calc(0)),max(calc(0))])
            self.assertEqual(got["free"],[min(calc(1)),max(calc(2))])

    def test_rational_family(self):
        a=np.array([-4,-4,-6,-5,-1])
        b=np.array([3,4,3,3,2])
        c=np.full(5,8)
        z=v.simultaneous([("a",-4,a,-8,-3),("b",3,b,0,4),("c",8,c,7,9)],4)
        x=sorted(max(Fraction((int(k)+4)**2,1)/Fraction(7,2),
                     Fraction((int(l)-3)**2,1)/Fraction(1,2)) for k,l in zip(a,b))
        self.assertEqual(z["critical_sq"],str(x[3]))
        self.assertEqual(z["terms"]["b"]["direction"],0)
        self.assertIsNone(z["terms"]["c"]["direction"])
        self.assertEqual(z["active"],2)

    def test_zero_endpoint_and_constants(self):
        st=v.simultaneous([("x",1,np.array([0,1,2]),1,1)],3)
        self.assertEqual(st["terms"]["x"]["direction"],0)
        s=v.simultaneous([("z",0,np.zeros(7,dtype=int),0,1)],6)
        self.assertIsNone(s["terms"]["z"]["interval"])
        self.assertEqual(s["active"],0)

    def test_joint_event(self):
        d=np.array([[-3,2,-1,1],[-1,2,0,1],[-3,1,-3,0],[0,3,1,2],[-1,0,-1,0]])
        self.assertEqual(v.event(d).tolist(),[[1,1],[1,0],[1,0],[0,0],[0,0]])

    def test_assignment(self):
        source=v.inputs()
        for tag,examples in source.items():
            n,m=v.SIZES[tag]
            items=[[[examples[g*m+2*w]["annotated"],["YN","YN"]] for w in range(m//4)] for g in range(n)]
            out=list(v.cues(tag,examples,items))
            self.assertEqual(len(out),n*m//4)
            self.assertTrue(all("both" in c["masks"] for c in out))
            items[-1][-1][0]^=1
            with self.assertRaises(AssertionError):list(v.cues(tag,examples,items))
