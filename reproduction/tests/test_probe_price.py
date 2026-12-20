from fractions import Fraction as F
from itertools import combinations
import unittest

from controls.curves import Head,splits
from controls.four_widths import fast
from controls.probe_price import Equations,exact_trial,plan
from controls.probe_audit import check,relax


class TestProbePrice(unittest.TestCase):
    def test_all_small_price_bounds(self):
        counts=[check(period) for period in range(2,7)]
        self.assertEqual(sum(x['multisets'] for x in counts),56429)
        self.assertEqual(sum(x['comparisons'] for x in counts),342)

    def test_small_measurements(self):
        for period in range(2,8):
            for m in [1,3]:
                n=m*period
                head=Head([1+i%2 for i in range(n)],[2+i%5 for i in range(n)],5,-1)
                vals=tuple(tuple(F(x*3+2,y+x+1) for x in range(n)) for y in (2,3))
                value=fast(head,vals)
                fit=head.fit([(i,k,value(i,k)) for t in range(1,m+1) for i,k in splits(period*t)])
                self.assertEqual(fit.free,period-1)
                for qty in range(1,period):
                    for targets in combinations(range(1,period),qty):
                        for q in range(qty,period):
                            for use_weight in [False,True]:
                                d=plan(period,targets,q,use_weight)
                                probes=d['probes']
                                self.assertLessEqual(len(probes),q)
                                self.assertEqual(sum(x[2]!=x[3] for x in probes),int(use_weight))
                                fit2=Equations(fit,[(row,value(*row)) for row in probes])
                                self.assertEqual(len(fit2.basis),len(probes))
                                for v in range(1,period):
                                    query=(v,period-v,F(7,4),F(1,4))
                                    if v in targets:
                                        self.assertEqual(fit2.value(query),value(*query))
                                    if v not in d['vertices']:
                                        with self.assertRaises(ValueError):
                                            fit2.value(query)

    def test_cycle_relaxation(self):
        self.assertEqual(relax(4,[(1,2),(2,3)]),(0,0))
        self.assertEqual(relax(4,[(1,2),(1,2),(2,3)]),(0,7))
        self.assertEqual(relax(4,[(0,3),(1,2),(2,3)]),(7,7))
        self.assertEqual(relax(4,[(1,1),(2,3)]),(0,1))

    def test_experimental_grid(self):
        for h in [1,2,3,7,12]:
            trials=exact_trial(h)['designs']
            self.assertEqual([v['positions'] for v in trials],
                             [26*h,22*h,18*h+5,11*h+5,18*h+5,min(11*h+5,10*h+8)])
        self.assertEqual(plan(96,[48,60,72,84],weighted=True)['positions'],128)

    def test_ordinary_repeats_and_inconsistency(self):
        head=Head([1]*8,[1]*8)
        value=fast(head,([1]*8,[2]*8))
        fit=head.fit([(i,k,value(i,k)) for i,k in splits(8)])
        p=(1,1,1,1)
        with self.assertRaises(ValueError):
            Equations(fit,[(p,value(*p)),(p,value(*p)+1)])
        duplicate=Equations(fit,[(p,value(*p))]*2)
        with self.assertRaises(ValueError):
            duplicate.value((1,1,2,1))

    def test_rejections(self):
        for args in [(1,[1]),(4,[]),(4,[0]),(4,[4]),(4,[1,3],1),
                     (4,[1],0),(4,[1],True),(4,[1],1,1),(4,[2.5])]:
            with self.assertRaises(ValueError):
                plan(*args)


if __name__=='__main__':
    unittest.main()

