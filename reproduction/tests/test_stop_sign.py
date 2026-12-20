"""Independently ask for one new grade at a time, including exact equalities."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase
from analysis import stop_sign as t,selected_log as s


class Stopping(TestCase):
    def test_nonpositive_upper_is_conclusive(self):
        self.assertTrue(t.closed(0,0))
        self.assertTrue(t.closed(-1,0))
        self.assertFalse(t.closed(0,1))
        self.assertTrue(t.closed(1,2))
        self.assertEqual(t.path({},'switch',((1,2,[],[]),(-1,0,[],[]))),[])

    def test_full_grid(self):
        for active in ([0,0,1],[0,0,0],[1,0,1]):
            for levels in ((1,1,0),('1/2',1,'1/2'),(0,0,0),(1,1,1)):
                cells=s.prepare([dict(group='g',pages=2,chosen=list(active),grades=list(levels))])
                off,priority=t.control.schedule(cells)
                for bits in product((0,1),repeat=3):
                    z={(q.row,q.slot):F(b) for q,b in zip(off,bits)}
                    oracle=t.fixation(cells,off,z)
                    for perm in [(0,1,2),(2,0,1)]:
                        orders={k:sorted(perm,key=v.__getitem__) for k,v in priority.items()}
                        for mode in t.METHODS:
                            path=t.path(orders,mode,oracle)
                            seen={}
                            for i in path:
                                state=s.conditional(cells,seen)
                                self.assertFalse(state['complete'])
                                rule=s.undecided(state) if mode=='switch' else mode
                                j=next(j for j in orders[rule] if (off[j].row,off[j].slot) not in seen)
                                self.assertEqual(i,j)
                                key=off[i].row,off[i].slot
                                seen[key]=z[key]
                            summary=s.conditional(cells,seen)
                            self.assertTrue(summary['complete'])
                            self.assertEqual(summary['positive_signs'],s.conditional(cells,z)['positive_signs'])

    def test_singleton_kept_in_size(self):
        g=[dict(group=i,questions=[None]*n) for i,n in [(0,2),(1,2),(0,1)]]
        data,z=t.example(g,lambda j,i,q:i%2,lambda j,i,q:[F(i),F(1-i)])
        self.assertEqual([x.w for x in data if x.selected],[F(1,5)]*2+[F(3,10)]*2)
        self.assertEqual(len(z),8)
        self.assertEqual([x.grade for x in data if not x.selected],[None]*4)

    def test_unchanged_first_action(self):
        cells=s.prepare([dict(group=0,pages=2,chosen=[0,0,1],grades=['3/4',1,'1/2'])])
        off,r=t.control.schedule(cells)
        orders={k:sorted(range(3),key=v.__getitem__) for k,v in r.items()}
        for v in (0,1,F(1,2)):
            case=t.fixation(cells,off,{(q.row,q.slot):F(v) for q in off})
            self.assertEqual(t.path(orders,'switch',case)[0],2)
