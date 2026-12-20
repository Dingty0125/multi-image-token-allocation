"""Exact checks for matching reported scores and preserving per-display slot counts."""
from itertools import product
from fractions import Fraction as F
import unittest
from analysis import seven,route_counts as r,transfer_joint as j

class Margins(unittest.TestCase):
    def test_two_opposing_inequalities(self):
        # Two questions, six equally informative readers and perfect localization.
        cols={k:[[(F(1,2),F(0),F(1,4),0),(F(0),F(1,2),F(1,4),0)],
                 [(F(0),F(1,2),F(1,4),0),(F(1,2),F(0),F(1,4),0)]] for k in j.FIELDS}
        chosen=(0,1)
        both=seven.problem('equal',cols,chosen)
        for i,row in enumerate(both):
            for t,(g,u) in enumerate(row):
                v=F(-int(i!=t),2)
                self.assertEqual(g,(v,)*7+(-v,)*7)
                self.assertEqual(u,((F(-3,4) if i==t else F(3,4)),)*6)
        other=seven.problem('7.one',cols,chosen)
        self.assertEqual(other[1][0][1],(F(1,4),))
        self.assertEqual(other[1][1][1],(F(-1,4),))

    def test_match_rejects_a_gain(self):
        cols={k:[[(F(1,2),F(1,3),F(1,3),0),(F(2,3),F(1,6),F(1,3),0)]] for k in j.FIELDS}
        exact=seven.problem('equal',cols,(0,))
        floor=seven.problem('3.one',cols,(0,))
        a=(F(1),)
        proof=seven.lp.certify(floor,(1,),(),(F(0),)*7,a)
        self.assertTrue(proof['exact'])
        with self.assertRaises(AssertionError):
            seven.lp.certify(exact,(1,),(),(F(0),)*14,(F(1,6),)*6)

    def test_compare_all_counts(self):
        for n,m in ((2,2),(4,2),(5,3),(3,4)):
            scores=[tuple(F((i+2*t+1)**2%11,11) for t in range(m)) for i in range(n)]
            smaller={}
            for a in product(range(m),repeat=n):
                k=tuple(a.count(t) for t in range(m))
                c=sum(row[t] for row,t in zip(scores,a))
                smaller.setdefault(k,[]).append((c,a))
            self.assertEqual(r.assignments(scores),{h:(min(y),max(y)) for h,y in smaller.items()})
            base=tuple((2*i+1)%m for i in range(n))
            lo,options=r.local(F(1,n),scores,base)
            c,_,_=r.evaluate(scores,base)
            for kind,y in options.items():
                brute={}
                for h,z in smaller.items():
                    moves=sum(abs(h[t]-base.count(t)) for t in range(m))//2
                    for _,a in z:
                        x,o,u=r.evaluate(scores,a)
                        j=(2*o-(x if kind=='J' else c)-u)/n
                        brute.setdefault(moves,[]).append((j,a))
                self.assertEqual({i:min(v) for i,v in brute.items()},y)
            self.assertLessEqual(lo['Jmin'],lo['Jfix_min'])

    def test_positive_and_zero(self):
        for first in (F(1),F(0),F(-1)):
            one={0:(first,(0,0)),1:(F(1,5),(0,1))}
            two={0:(F(0),(1,0)),1:(F(-1,8),(1,1))}
            result=r.budget([one,two])
            expected=[first,min(F(1,5),first-F(1,8)),F(3,40)]
            self.assertEqual(result['curve'],list(map(str,expected)))
            self.assertEqual(result['moves'],None if first>0 else 0)

    def test_can_cross_then_recover(self):
        one={0:(F(3,10),(1,)),1:(F(-1,2),(0,))}
        two={0:(F(1,2),(0,)),1:(F(3,5),(1,))}
        result=r.budget([one,two])
        self.assertEqual(result['curve'],['4/5','0','1/10'])
        self.assertEqual(result['moves'],1)
        self.assertEqual(result['policy'],[[0],[0]])

if __name__=='__main__':unittest.main()
