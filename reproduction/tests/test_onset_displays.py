"""Independent display-level enumeration and checks of sharp paired-grade ranges."""
import unittest
from itertools import product

from analysis import onset_displays as orders
from rerun import onset_history as base


class DisplayOrders(unittest.TestCase):
    def test_every_binary_pattern(self):
        seq=list(product((0,1),repeat=6))
        def code(r):
            b,o,m,c,n,d=r
            return b,m,c,o,b,n,d,o
        def forward(x):
            return x==(0,0,1,1,0,1,0,1)
        def reverse(x):
            return x==(0,1,0,1,0,0,1,1)
        for a,b in product(seq,repeat=2):
            x,y=code(a),code(b)
            gain=int(x[0]==y[0]==0 and x[3]==y[3]==1)
            both=[gain*u*v for u,v in zip(x,y,strict=True)]
            p=both[1]-both[2]
            q=both[5]-both[6]
            self.assertEqual(orders.values(a,b),(p,q,q-p,
                             int(forward(x) and forward(y)),int(reverse(x) and reverse(y)),
                             int(forward(tuple(both))),int(reverse(tuple(both)))))
            self.assertEqual(orders.values(a,b),orders.values(b,a))

    def test_all_possible(self):
        self.assertEqual(orders.limits((-1,)*6,(-1,)*6),
                         ((-1,1),(-1,1),(-2,2),(0,1),(0,1),(0,1),(0,1)))
        self.assertEqual(orders.limits((1,-1,-1,-1,-1,-1),(-1,)*6),((0,0),)*7)

    def test_replay(self):
        DATA=base.DATA
        extra=base.read(DATA/base.SUPPLEMENT)
        output=orders.analyze()
        self.assertEqual(set(output),set(base.REFERENCE))
        for key,panels in output.items():
            inputs=base.read(DATA/"grids"/(key+".json.gz"))
            for name,obj in panels.items():
                literal=name=="literal"
                rows={}
                for old,add in zip(inputs["examples"],extra[key]["examples"],strict=True):
                    label=(old["group"],old["iteration"],old["display"])
                    self.assertNotIn(label,rows)
                    path=old|add
                    take=[4]+[4+f*(1-2*old["slot"]) for f in (1,3,4)]
                    choices=[]
                    for graded,capped,tied in [
                        ("whole_exact" if literal else "whole_prefix","whole_cap","whole_tie"),
                        ("exact" if literal else "score","cap","tie")]:
                        choices.extend([(0,1) if path[capped][i] or path[tied][i] else (path[graded][i],)
                                        for i in take])
                    rows[label]=[p for p in product(*choices) if p[0]==p[4] and p[3]==p[7]]
                lo=[0]*7
                hi=[0]*7
                for g,t in product(range(inputs["groups"]),range(4)):
                    options=[]
                    for a,b in product(rows[g,t,0],rows[g,t,1]):
                        valid=all(r[0]==0 and r[3]==1 for r in (a,b))
                        p,q=([(a[j] & b[j])-(a[j+1] & b[j+1]) for j in (1,5)] if valid else (0,0))
                        options.append((p,q,q-p,int(a==b==(0,0,1,1,0,1,0,1)),
                                        int(a==b==(0,1,0,1,0,0,1,1)),int(q-p==2),int(q-p==-2)))
                    for j,series in enumerate(zip(*options,strict=True)):
                        lo[j]+=min(series)
                        hi[j]+=max(series)
                self.assertEqual(obj["limits"],{f:[lo[j],hi[j]] for j,f in enumerate(orders.FIELDS)})
        z=output["mheval7"]["default"]
        self.assertEqual([z[k] for k in ("one","both","pairs","PM","PC","QM","QC")],[86,24,19,3,19,14,7])
        self.assertEqual((z["counts"]["and_switch"],z["counts"]["twice"]),(5,0))


if __name__=="__main__":
    unittest.main()
