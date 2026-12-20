"""Invariants for grouped grades and transported rankings."""
from itertools import product
import unittest
from analysis import orders,slot_effects


class OrderChecks(unittest.TestCase):
    def test_early(self):
        d=orders.read(orders.DATA/'obtest3.json.gz')
        m=orders.report(d)
        g=m['geometry']['L0.conditional']
        self.assertEqual(g['pooled']['D'],103423)
        self.assertEqual(g['pooled']['E'],31)
        self.assertEqual(g['exact_floor'],772)
        self.assertEqual(g['hidden_change'],772)
        self.assertEqual(g['first_slot_counts']['second'],1567)
        self.assertEqual(g['first_slot_counts']['clipped'],0)
        table=m['transitions']['O-to-B']
        self.assertEqual(sum(table[3]),496)
        self.assertEqual(sum(row[3] for row in table),531)
        self.assertEqual(sum(table[3][:3]),12)
        self.assertEqual(sum(v[3] for v in table[:3]),47)
        self.assertAlmostEqual(m['means']['gap.O-C'],63/798)
        t=m['transitions']['O-to-RD']
        self.assertEqual((t[2][1],t[1][2]),(23,0))

    def test_linked_changes(self):
        for x,y,p,q in product((0.,.3,.5,1.),repeat=4):
            v=slot_effects.min_change([x-p,x-q,y-p,y-q])
            self.assertAlmostEqual(v,min(x,y)-min(p,q))
        for a,b in product((-1,-.25,0,.25,1),repeat=2):
            r=slot_effects.region(a,b)
            for f in (0.,.25,.5,.75,1.):
                valid=bool(r and (f>r['lower'] or r['left_closed'] and f==r['lower'])
                           and (f<r['upper'] or r['right_closed'] and f==r['upper']))
                self.assertEqual(f*a+(1-f)*b>0,valid)

    def test_all_available(self):
        for p in orders.DATA.glob('*.json.gz'):
            d=orders.read(p)
            names=orders.family(d['reader'])
            self.assertEqual(len(names),dict(early=12,cut=20,stable=24)[d['reader']])
            for f in ('score','exact'):
                scores=orders.aggregate(orders.scores(d,f))
                self.assertTrue(set(names)<=scores.keys())
                for k in d['columns']:
                    a,b=[scores[v+'.'+k] for v in ('first','second')]
                    self.assertAlmostEqual((a+b)/2,scores['avg.'+k])
                    self.assertAlmostEqual(b-a,scores['gap.'+k])
                    self.assertLessEqual(scores['both.'+k],min(a,b)+1.e-14)
                    self.assertAlmostEqual(a+b,scores['original.'+k]+scores['reverse.'+k])
            if d['corpus']=='pages':
                with self.assertRaises(ValueError):
                    orders.transition(d,'B','O')
if __name__=='__main__':
    unittest.main()
