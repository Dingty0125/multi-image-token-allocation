"""Sharp conditional curves, strict open sets, transfer and adversarial grade checks."""
from fractions import Fraction as F
from itertools import product,permutations
from unittest import TestCase
from random import Random
from analysis import mix_inputs as data, mix_laws as law, mix_common as main, mix_robust as robust


class Mixtures(TestCase):
    def test_every_vertex(self):
        rng=Random(261203)
        for ids in ([[0],[1,2]],[[1,4,5],[0,2,3]],[[0,1,2,3,4]]):
            n=sum(map(len,ids))
            for _ in range(5):
                d=[F(rng.randint(-4,4),9) for i in range(n)]
                ranks=law.orders(ids,d)
                for p in set(law.knots(ids))|set(law.READOUT):
                    all_outcomes=[]
                    for rows in product(*(permutations(row) for row in ids)):
                        x=law.allocate(rows,p)
                        all_outcomes.append(sum(z*v for z,v in zip(x,d,strict=True))/n)
                    for k,f in zip(law.DIRECTIONS,(max,min),strict=True):
                        path=law.curve(ranks[k],F(),d)
                        self.assertEqual(law.evaluate(path,p),f(all_outcomes))
                        self.assertEqual(law.evaluate(path,p),law.mean(v*w for v,w in
                                             zip(d,law.allocate(ranks[k],p),strict=True)))

    def test_open_sets(self):
        q=F(1,4)
        # An isolated equality must separate two otherwise positive intervals.
        t={i*q:v for i,v in enumerate(map(F,[1,1,0,1,-1]))}
        self.assertEqual(law.positive_regions([t]),[[0,2*q],[2*q,F(7,8)]])
        y={x:2*x-F(2,3) for x in t}
        self.assertEqual(law.positive_regions([t,y]),[[F(1,3),F(1,2)],[F(1,2),F(7,8)]])
        self.assertEqual(law.positive_regions([y,{i:-v for i,v in y.items()}]),[])

    def test_upper(self):
        groups=[[0,2],[1]]
        rows=[('A',F(-1),list(map(F,[3,2,2,-5,-9,2]))),('B',F(2),list(map(F,[-3,4,3,1,-5,1])))]
        for weights in ([F(1),F(0)],[F(3,5),F(2,5)]):
            free=main.dual_bound(rows,groups,weights,None)
            cells=[]
            for p in (F(0),F(1,2),F(1)):
                fixed=main.dual_bound(rows,groups,weights,p)
                values=[]
                for a,b in product(([0,2],[2,0]),repeat=2):
                    x=law.allocate([a,[1]],p)
                    y=law.allocate([b,[1]],p)
                    val=main.values(rows,x,y)
                    values.append(sum(v*s for v,s in zip(weights,val.values(),strict=True)))
                    self.assertLessEqual(min(val.values()),fixed)
                self.assertEqual(max(values),fixed)
                cells.append(fixed)
            self.assertEqual(max(cells),free)

    def test_counts(self):
        a,b=[1,0,0,1],[0,1,0,1]
        self.assertTrue(main.balance(['x','x','y','z'],a,b)['identical'])
        self.assertEqual(main.balance(['x','y','z','z'],a,b)['moved'],16)
        with self.assertRaises(AssertionError):
            main.audit([('k',F(0),[F(1)]*8)],[[0,2],[1,3]],a,b,None,discrete=True)

    def test_terms(self):
        cap=[1,1,32,1,0,0,0,0]
        later=[.5,.5,5,0,0,1,0,0]
        self.assertEqual(data.signed([(F(1),(1,cap)),(F(-1),(1,cap))]),[0]*5)
        self.assertEqual(data.signed([(F(1),(1,cap)),(F(-1),(2,later))]),[.5,-.5,.5,-1,1])
        signed=law.box_total([F(-1)],[list(map(F,[.5,-.5,.5,-1,1]))])
        self.assertEqual(signed,[-.5,-.5,.5,-1,1])
        with self.assertRaises(AssertionError):data.signed([(F(1),(1,cap)),(F(-1),(1,later))])

    def test_adjustments(self):
        rng=Random(67)
        names=('m.over','m.under')
        sets=[[0,2],[1]]
        p=[[F(1,3),F(-2),F(1,2)],[F(),F(1,4),F(6)]]
        for _ in range(4):
            entries={name:[[F(rng.randint(-3,2),3) for h in range(3)] for i in range(3)] for name in names}
            mix={names[0]:F(1,4),names[1]:F(3,4)}
            ceiling=robust.bound(entries,sets,mix,p)
            for x in product(range(3),repeat=3):
                for y in (x,x[::-1]):
                    out=robust.inspect(entries,sets,['p','q','p'],[x,y])
                    self.assertGreaterEqual(ceiling,F(out['exact']))

    def test_recovery(self):
        from analysis.mix_impact import direction,evaluate,CELLS
        rows=[(j,[F(1),F(0),F(0)],1,{c:(F(1-j),F(j)) for c in CELLS}) for j in (0,1)]
        no_change=direction([F(),F()],[F(1),F(-1)])
        self.assertIsNone(no_change['added'])
        self.assertEqual(no_change['net'],0)
        z=direction([F(1),F(-1)],[F(1),F(-1)])
        self.assertEqual(z['net'],1)
        report=evaluate(rows,[F(1),F(0)],[F(0),F(1)])
        self.assertEqual(report['movements']['difference'],2)
        self.assertTrue(all(z['net']==1 for z in report['cells'].values()))

    def test_frozen(self):
        import json
        from analysis import mix_profiles as profiles
        specs,table,priority=data.prepare('window')
        self.assertEqual(len(law.strata(specs)),21)
        plan=json.loads((data.DATA/profiles.FROZEN).read_bytes())
        joint=main.schedules(table,law.strata(specs),plan)
        self.assertEqual(plan,joint)
        self.assertGreater(F(joint['short']['binary']['summary']['exact']),0)
        self.assertLess(F(joint['short']['9/10']['summary']['upper_exact']),0)
        grades=json.loads((data.DATA/'matched-ties.json').read_bytes())
        self.assertEqual(robust.report(frozen=grades),grades)
        self.assertGreater(F(grades['first']['individual']['exact']),0)
        self.assertLess(F(grades['any']['ceiling']['exact']),0)
