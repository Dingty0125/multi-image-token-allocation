"""Exact constructive schedules, branch coverage and sensitivity at a shared action."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase
from analysis import order_small as s,order_branches as b,order_review as r
from analysis.order_scores import Call


class Small(TestCase):
    def test_all_tables(self):
        for k,n in ((1,9),(2,42)):
            groups=[]
            for i in range(4):
                groups.append([row for row in product(range(k+1),repeat=4) if row[i]==0 and sum(row)==k])
            items=[q for q in product(*groups) if all(sum(w)==k for w in zip(*q))]
            self.assertEqual(len(items),n)
            self.assertEqual(tuple(items),s.tables(k))
            for t in [(0,1,2,3),(0,0,2,3),(0,1,2,2),(0,0,1,1)]:
                for m in items:self.assertEqual(s.works(m,t),s.works(tuple(zip(*m)),t))

    def test_branches(self):
        u=(F(-1),F(1))+tuple(F() for _ in range(10))
        v=(F(1),F(-1))+u[2:]
        choices=[[(None,u),(None,u),(None,v)]]
        prices=lambda j:[int(i==j) for i in range(12)]
        data=dict(size=2,proof=dict(split=0,parts=[dict(prices=prices(0)),dict(prices=prices(1))]))
        self.assertEqual(b.verify(choices,data)['upper'],-1)
        data['proof']['parts'].pop()
        with self.assertRaises(AssertionError):b.verify(choices,data)
        data['proof']['parts'].append(dict(prices=prices(0)))
        with self.assertRaises(AssertionError):b.verify(choices,data)

    def test_freed_actions(self):
        a=Call('a',F(1,2),0,1,True,True)
        same=Call('a',F(1,2),0,1,True,True)
        c=Call('b',F(3,4),1,2,False,True)
        self.assertEqual(r.signed(a,same),0)
        self.assertEqual(r.signed(a,c),-F(3,4))
        self.assertEqual(r.signed(c,a),-F(1,4))

    def test_four_price_bound(self):
        result,_=r.weighted(s.t.read())
        self.assertLess(result['case'],0)
        self.assertLessEqual(result['common'],result['case'])

    def test_replay(self):
        result,cert=s.run()
        self.assertEqual(result['1']['verdict'],'impossible')
        self.assertLess(cert['1']['result']['high'],0)
        self.assertEqual(result['2']['verdict'],'feasible')
        self.assertGreater(cert['2']['result']['low'],0)
        self.assertEqual(result['2']['witness']['sessions'],119*8)
        for k in ('1','2'):self.assertEqual(len(cert[k]['cases']),119)
