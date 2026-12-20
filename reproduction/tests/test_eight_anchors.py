"""Eligibility, signed sparse recovery and shifts on matched anchors."""
from itertools import product
from fractions import Fraction as F
import unittest
from analysis import eight_anchors as anchors, eight_choices as raw


class ChangeOfReference(unittest.TestCase):
    def test_lookup(self):
        for row in product(range(2),repeat=8):
            for m in ("QP","PQ"):
                u,t,b,c=((0,5,1,4) if m=="QP" else (2,7,3,6))
                ok=(row[u]==0 if m=="QP" else row[t]==1)
                diff=int(row[t]>row[u])*(row[b]-row[c])
                self.assertEqual(anchors.lookup(row,m),(int(ok),int(ok and row[b]!=row[c]),diff))

    def test_regrade_membership(self):
        for v in product(range(2),repeat=8):
            for mode,(b,o,x,y,extra) in anchors.PROFILE.items():
                flags=tuple(int(i in (0,7,x,extra)) for i in range(8))
                actual=anchors.extrema(v,flags,mode)
                allowed=[(w,1-w) if f else (w,) for w,f in zip(v,flags,strict=True)]
                terms=[]
                for r in product(*allowed):
                    g=r[7]*(1-r[0])
                    h=r[o]*(1-r[b])
                    d=r[x]-r[y]
                    terms.append((d*g,d*h,d*(h-g)))
                expected=[(col[0],min(col),max(col)) for col in zip(*terms)]
                self.assertEqual(tuple(expected),actual)

    def test_restricted_access(self):
        class Guard:
            def __init__(self,v,allowed):
                self.scores=v
                self.allowed=allowed
                self.used=[]
            def __getitem__(self,k):
                if k not in self.allowed:raise AssertionError("unscheduled request")
                self.used.append(k)
                return self.scores[k]
        for raw in product(range(2),repeat=8):
            for mode in ("QP","PQ"):
                extra=5 if mode=="QP" else 2
                candidates=(1,4) if mode=="QP" else (3,6)
                gate=raw[0]==0 if mode=="QP" else raw[7]==1
                active=gate and raw[candidates[0]]!=raw[candidates[1]]
                row=Guard(raw,{0,1,3,4,6,7}|({extra} if active else set()))
                _,queried,estimate=anchors.lookup(row,mode)
                self.assertEqual(row.used.count(extra),int(active))
                self.assertEqual(queried,int(active))
                _,h,d=anchors.state(raw,mode)
                self.assertEqual(estimate,h*d)

    def test_published_inputs(self):
        two=raw.load(raw.ROOT,"factor/fxtext7","text",226)
        u=raw.load(raw.ROOT,"hint/hteval7","hint",174)[::4]
        panels={tag:{m:anchors.panel(raw.sample(r,tag),m) for m in anchors.PROFILE}
                for tag,r in (("two",two),("U",u))}
        for mode,limits,radii,look in (("QP",[-26,91,117],[35,46,33],(959,262)),
                                       ("PQ",[11,229,218],[38,65,47],(1760,448))):
            a=anchors.pool(panels,("two","U"),mode)
            self.assertEqual([v["net"][0] for v in a["terms"].values()],limits)
            self.assertEqual([v["radius"] for v in a["terms"].values()],radii)
            self.assertEqual([v["sign"] for v in a["terms"].values()],[0,1,1])
            self.assertEqual((a["eligible"],a["read"]),look)
            self.assertFalse(a["resolved_reversal"])
            self.assertTrue(all(v["total"]==226**226*174**174 for v in a["terms"].values()))
            self.assertLessEqual(sum(1-F(v["through"],v["total"]) for v in a["terms"].values()),F(3,120))
        self.assertEqual(sum(anchors.pool(panels,("two",),m)["read"] for m in anchors.PROFILE),528)


if __name__=="__main__":
    unittest.main()
