"""Compare the exact reassignment bounds to every completion of small tables."""
from itertools import product,permutations
from fractions import Fraction as F
from random import Random
from unittest import TestCase
from analysis import vote_audit as audit


class Votes(TestCase):
    def test_match(self):
        rng=Random(1241)
        for n in range(1,8):
            for _ in range(5):
                a=[[rng.randrange(-6,7) for j in range(n)] for i in range(n)]
                low,x=audit.assignment(a)
                self.assertEqual(sorted(x),list(range(n)))
                self.assertEqual(low,min(sum(a[i][t] for i,t in enumerate(z)) for z in permutations(range(n))))
        with self.assertRaises(ValueError):audit.assignment([[1,2]])

    def test_exhaustive(self):
        for a,m in [([0,1],2),([0,0,1],2),([0,0,1],3),([0,0,0],2),([0,1,2],3)]:
            n=len(a)
            views=[dict(group='g',pages=m,chosen=a,grades=[F(i+1,n) for i in range(n)])]
            options=[(i,t) for i,x in enumerate(a) for t in range(m) if x!=t]
            for j in range(len(options)+1):
                supplied=[(*entry,F(1,4)) for entry in options[:j]]
                report=audit.report(views,supplied)
                all_results=[]
                for bits in product((0,1),repeat=len(options)-j):
                    scores={(i,t):F(i+1,n) for i,t in enumerate(a)}
                    scores.update({(i,t):v for i,t,v in supplied})
                    scores.update(dict(zip(options[j:],bits)))
                    for assign in set(permutations(a)):
                        own=sum(scores[i,r] for i,r in enumerate(assign))/F(n)
                        other=sum(scores[i,t] for i in range(n) for k,t in enumerate(assign) if i!=k)/F(n*(n-1))
                        z=sum(scores.values())/F(n*m)
                        all_results.append({'C-Z':own-z,'J':2*other-own-z})
                for goal in audit.GOALS:
                    out=report['results'][goal]
                    self.assertEqual(F(out['lower']['exact']),min(x[goal] for x in all_results))
                    self.assertEqual(sorted(a),sorted(out['allocation'][0]))
                self.assertEqual(len(options)-j,report['missing'])

    def test_closed(self):
        views=[dict(group=0,pages=2,chosen=[0,0],grades=[1,1])]
        initial=audit.report(views,[])
        self.assertFalse(initial['both_positive'])
        new=audit.report(views,[(0,1,0)])
        self.assertTrue(new['both_positive'])
        self.assertEqual(new['missing'],1)
        self.assertEqual(new['next'],[])
        for extra in ([(0,0,1)],[(1,1,0),(1,1,0)],[(1,1,'-0.4')],[(True,1,0)]):
            with self.assertRaises(ValueError):audit.report(views,extra)

    def test_order_and_singleton(self):
        views=[dict(group=0,pages=3,chosen=[0]),dict(group=0,pages=3,chosen=[0,0,1],grades=[1,0,1])]
        units,known=audit.prepare(views)
        self.assertEqual(known,{(0,0):1,(1,0):0,(2,1):1})
        self.assertEqual(len(audit.order(units,'envelope')),6)
        self.assertEqual(audit.order(units,'weight')[0],(0,0,1))
        for method in audit.METHODS:
            self.assertEqual(len(set(audit.order(units,method))),6)
        with self.assertRaises(ValueError):audit.order(units,'other')
