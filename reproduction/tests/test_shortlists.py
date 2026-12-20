"""Enumerate all small actions independently. The production algorithm never needs these sets."""
from fractions import Fraction as F
from itertools import combinations
from unittest import TestCase
import random
from analysis import shortlists as s


class TestShortlists(TestCase):
    def test_subsets(self):
        rng=random.Random(135)
        for m in range(1,10):
            for _ in range(10):
                labels=rng.choices([None]+list(range(m)),k=rng.randrange(1,8))
                score=[F(rng.randrange(8),12) for _ in range(m)]
                for k in range(1,m+1):
                    def bounds(rows):
                        vals={}
                        for row in rows:
                            p=sum(labels.count(a) for a in row)
                            vals.setdefault(p,[]).append(sum(score[a] for a in row))
                        return {p:(min(v),max(v)) for p,v in vals.items()}
                    self.assertEqual(bounds(combinations(range(m),k)),bounds(s.choices(labels,score,k)))

    def test_saturation(self):
        views=[dict(group='a',pages=2,labels=[[0],[1],[None]])]
        z=s.analyze(views,5)
        self.assertEqual(z['saturated'],3)
        self.assertEqual(z['own_range'],[s.value(F(2,3))]*2)
        self.assertIsNone(z['J']['lower']['specified'])
        self.assertEqual(z['J']['lower']['last']['target'],s.value(F(0)))

    def test_uniform(self):
        z=s.analyze([dict(group=0,pages=4,labels=[[0],[0],[0]])],2)
        self.assertEqual(z['uniform']['exact'],'1/2')
        self.assertEqual(z['O']['lower']['specified']['target']['exact'],'4/5')
        self.assertEqual(z['J']['lower']['specified']['target']['exact'],'3/10')
        self.assertEqual(z['J']['lower']['last']['C']['exact'],'1/2')

    def test_component(self):
        v=[dict(group='g',pages=2,labels=[[0],[0]]),
           dict(group='g',pages=2,labels=[[0]]),dict(group='h',pages=2,labels=[[0],[1]])]
        x=s.validate(v)
        self.assertEqual([a for a,b in x],[F(1,5),F(3,10)])
        w=[dict(v[0],denominator=3),v[-1]]
        self.assertEqual(list(s.suppliers(v,1)),list(s.suppliers(w,1)))

    def test_input(self):
        v=dict(group=0,pages=3,labels=[[1],[0]])
        for bad in (dict(group=None),dict(pages=True),dict(labels=[[1],[3]]),
                    dict(labels=[[True],[2]]),dict(labels=[[],[2]]),
                    dict(denominator=1),dict(rankings=[[1,1,2],[0,1,2]])):
            with self.assertRaises(ValueError):s.validate([{**v,**bad}])
        with self.assertRaises(ValueError):s.validate([dict(v,labels=[[1]])])
        with self.assertRaises(ValueError):s.analyze([v],0)

    def test_ranking(self):
        v=[dict(group='g',pages=3,labels=[[0],[0,1],[2]],rankings=[[1,0,2],[1,2,0],[0,1,2]])]
        store={}
        z=s.analyze(v,2,saved=store)
        self.assertEqual(z['observed']['C']['exact'],'1/2')
        self.assertEqual(z['observed']['O']['exact'],'2/3')
        self.assertEqual(z['observed']['J']['exact'],'1/6')
        for h,picks in store.items():
            self.assertEqual(s.digest(picks),h)
            self.assertEqual(len(picks),3)
            self.assertLessEqual(sum(isinstance(a,dict) for a in picks),1)
