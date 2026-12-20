"""Box extrema, signs, changing group sizes, and the first certifying read."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from unittest import TestCase
import json
from analysis import selected_log as s,selected_cost as budget,check_order as contrast

EXAMPLE=Path(__file__).resolve().parents[1]/'example'


class Log(TestCase):
    def test_direct_assignment(self):
        pool=s.prepare([dict(group=0,pages=3,chosen=[0,0,2],grades=['1/3',1,0])])
        unknown=[(x.row,x.slot) for x in pool if not x.selected]
        stats={k:[] for k in s.TERMS}
        for marks in product([0,1],repeat=len(unknown)):
            table=dict(zip(unknown,marks))
            table.update({(x.row,x.slot):x.grade for x in pool if x.selected})
            c=F(4,9)
            z=sum(table.values())/9
            choice=[0,0,2]
            o=sum(table[i,t] for i in range(3) for j,t in enumerate(choice) if i!=j)/F(6)
            for k,v in zip(s.TERMS,(o,c-z,o-z,2*o-c-z)):stats[k].append(v)
            all_known=s.conditional(pool,dict(zip(unknown,marks)))
            self.assertTrue(all_known['complete'])
            self.assertEqual(F(all_known['limits']['J']['upper']['exact']),2*o-c-z)
        limits=s.bound(pool)['limits']
        for k,v in stats.items():
            self.assertEqual(list(q['exact'] for q in limits[k].values()),[str(min(v)),str(max(v))])

    def test_empty_eligible_and_input_errors(self):
        a=dict(group=0,pages=2,chosen=[0,1])
        for bad in ([],[dict(a,chosen=[1])],[dict(a,pages=1)],[dict(a,chosen=[0,2])],
                    [dict(a,grades=[1])],[dict(a,grades=[False,1])],[dict(a,denominator=1)],
                    [a,dict(a,grades=[1,0])],[dict(a,chosen=[True,1])]):
            with self.assertRaises(ValueError):s.prepare(bad)
        q=s.prepare([a])
        with self.assertRaises(ValueError):s.bound(q)
        with self.assertRaises(ValueError):s.bound(q,1,0)
        with self.assertRaises(ValueError):s.bound(q,'1/2','4/5')
        with self.assertRaises(ValueError):s.conditional(q,{})
        multi=s.prepare([a,dict(a,pages=3)])
        with self.assertRaises(ValueError):s.bound(multi,1,1)
        with self.assertRaises(ValueError):s.value('1.1')
        self.assertEqual(s.value(.2),F(1,5))

    def test_exact_mass_constraint(self):
        pool=s.prepare([dict(group='p',pages=2,chosen=[0,1,1])])
        # Equal weights. Fix half-integral totals so every extreme point is on this grid.
        own=F(1,2)
        z=F(5,12)
        out=s.bound(pool,own,z)
        attained={k:[] for k in s.TERMS}
        for q in product([0,F(1,2),1],repeat=6):
            if sum(q)!=z*6 or q[0]+q[3]+q[5]!=own*3:continue
            o=(2*q[1]+q[2]+q[3]+q[4]+q[5])/F(6)
            for k,v in zip(s.TERMS,(o,own-z,o-z,2*o-own-z)):attained[k].append(v)
        for k,y in attained.items():
            self.assertEqual([min(y),max(y)],[F(t['exact']) for t in out['limits'][k].values()])
        self.assertEqual(s.optimum([(F(1,3),F(4,5))],0,1),0)
        self.assertEqual(s.optimum([],None,1),0)
        with self.assertRaises(ValueError):s.optimum([],1,1)

    def test_same_votes(self):
        cells=s.prepare([dict(group=1,pages=3,chosen=[1,1,1],grades=[1,1,1])])
        r=s.bound(cells)
        self.assertEqual(r['limits']['J'],r['limits']['C-Z'])
        self.assertEqual(r['limits']['O']['lower']['exact'],'1')
        self.assertFalse(r['complete'])
        # Eligibility of one credit below one is enough to make the strict lower limit positive.
        p=s.conditional(cells,{(0,0):'3/4'})
        self.assertTrue(p['majority'])
        self.assertIsNone(s.undecided(p))
        self.assertTrue(s.bound(cells,1,'2/3')['majority'])
        self.assertFalse(s.bound(cells,1,1)['positive_signs']['J'])

    def test_denominators_and_remaining(self):
        views=[dict(group='z',pages=2,chosen=[1]),dict(group='z',pages=2,chosen=[0,1],grades=[0,1]),
               dict(group='x',pages=2,chosen=[1,1],grades=[1,1])]
        cells=s.prepare(views)
        trimmed=s.prepare([dict(views[1],denominator=3),views[2]])
        self.assertEqual(cells,trimmed)
        self.assertEqual([x.w for x in cells if x.selected],[F(1,5)]*2+[F(3,10)]*2)
        for extra in ({(2,1):0},{(False,1):0},{(2,0):2},{(-1,0):1}):
            with self.assertRaises(ValueError):s.conditional(cells,extra)
        with self.assertRaises(ValueError):s.bound(cells,'1/4')

    def test_decisions_in_either_order(self):
        q=s.prepare(json.loads((EXAMPLE/'selected.json').read_bytes()))
        data=json.loads((EXAMPLE/'extra.json').read_bytes())
        self.assertEqual([(x.row,x.slot) for x in s.next_actions(q)[:2]],[tuple(x[:2]) for x in data])
        extra={(i,t):z for i,t,z in data}
        first=s.conditional(q,{(2,0):'1/4'})
        second=s.conditional(q,extra)
        self.assertEqual(first['positive_signs'],{'J':None,'C-Z':True})
        self.assertEqual(second['positive_signs'],{'J':False,'C-Z':True})
        self.assertTrue(second['complete'])
        self.assertFalse(second['majority'])
        self.assertEqual(second['limits']['J']['upper']['exact'],'-1/128')
        # Three-way display with one minority choice. A good unexpected answer resolves J first.
        a=s.prepare([dict(group=0,pages=2,chosen=[0,0,1],grades=[1,1,0])])
        part=s.conditional(a,{(2,0):1})
        self.assertEqual(part['positive_signs'],{'J':True,'C-Z':None})
        self.assertEqual(s.undecided(part),'C-Z')

    def test_prefix_cost(self):
        q=s.prepare([dict(group=1,pages=2,chosen=[0,0,0],grades=[1,1,1])])
        full={(x.row,x.slot):x.grade if x.selected else F(int(x.row!=2)) for x in q}
        baseline=s.bound(q)
        self.assertEqual(budget.cost(q,full,baseline,'J',('J',))['first'],3)
        self.assertEqual(budget.cost(q,full,baseline,'J',('J',),True)['first'],1)
        pieces=contrast.fixture(q,contrast.schedule(q)[0],full)
        self.assertEqual(contrast.actions([0,1,2],pieces),3)
        self.assertEqual(contrast.actions([2,1,0],pieces),1)
