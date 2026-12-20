"""The role conditioning, exact vertices, strict intervals and cancellation checks."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase
from analysis import order_types as t,order_scores as v,order_inputs as d
from analysis.order_search import quantize


class Scores(TestCase):
    def test_aliases(self):
        x,y,z=[v.Call(k,F(g),i,1,f,f) for i,(k,g,f) in enumerate([
            ('x',0,True),('y',1,False),('z',0,False)])]
        a=v.merge([(F(1,4),x),(F(1,4),x),(v.HALF,y)])
        b=v.merge([(v.HALF,x),(v.HALF,z)])
        r=v.differences([a],[b])
        self.assertEqual({r[k] for k in v.BOUNDS},{v.HALF})
        self.assertEqual(r['tv'],v.HALF)
        self.assertEqual(r['higher'],1)
        self.assertEqual(r['absolute'],v.HALF)
        self.assertEqual(v.differences([a],[a])['any_max'],0)

    def test_different_reference_aliases(self):
        # Use a live duplicate to test all column types and the grade averaging.
        views,_=d.source.read('double')
        r=next(t for g in views for t in g['questions'] if len(t['targets'])>1)
        grades=r['readers']['3']['calls']['one0']
        self.assertEqual(len(grades),2)
        y=d.emission('x',0,grades)
        self.assertEqual(y.grade,(F(grades[0][0])+F(grades[1][0]))/2)
        self.assertEqual(y.generated,grades[0][2])

    def test_opposite_display_effects(self):
        def display(reverse):
            x,y=[v.Call(k,F(int((k=='a')!=reverse)),int(k=='b'),2,False,False) for k in ('a','b')]
            rows=[[x if (i-j)%4==1 else y for j in range(4)] for i in range(4)]
            fees=dict(Shared=v.charge(0,768,0,0,60,0,0,0))
            return v.Execution(4,rows,{},fees,None)
        a,b=display(False),display(True)
        joint=v.Case(0,[0,1],F(1),[a,b])
        solo=v.Case(0,[0],F(1),[a])
        self.assertEqual(v.single(joint)[0]['full_width'],0)
        self.assertGreater(v.single(solo)[0]['order_width'],0)

    def test_conditioning(self):
        case=d.blocks('window')['3.one'][0]
        x=v.theory.analyze(case.table,[case.C]*4)
        laws=v.theory.laws(x)
        for name,rows in v.distributions(case,laws).items():
            if name not in laws:continue
            for view,r in enumerate(case.displays):
                for j in range(4):
                    prob={}
                    for i,k in t.permutations(range(4),2):
                        if j in (i,k):
                            c=r.cross[i][j]
                            prob[c]=prob.get(c,0)+2*laws[name][i][k]
                    self.assertEqual(rows[4*view+j],{k:v for k,v in prob.items() if v})


class Polygons(TestCase):
    def test_repeated(self):
        for labels in ((0,1,2,3),(0,0,2,3),(0,1,2,2),(0,0,2,2)):
            k,a,b=t.direction(labels)
            item=t.Unit(labels,k,a,b,{}, {})
            for p in (*t.KNOTS,F(1,8),F(2,5),F(5,7)):
                points=t.vertices(k,p)
                for dx,dy in product(range(-2,3),repeat=2):
                    top,r,s=t.argmax(k,p,dx,dy)
                    self.assertEqual(top,r*dx+s*dy)
                    self.assertTrue(all(x*dx+y*dy<=top for x,y in points))
                for x,y in points:
                    l=t.couple(item,p,x,y)
                    self.assertEqual(l['Y'],list(map(list,zip(*l['X']))))
                    triple=tuple(map(F,quantize(k,p,x,y)))
                    self.assertTrue(t.feasible(k,*triple))
                    self.assertLess(max(abs(z-u) for z,u in zip(triple,(p,x,y))),1e-8)

    def test_all_two_repeat_projections(self):
        for h,k in product(range(4),repeat=2):
            if h+k==0:continue
            possible=set()
            for a,b,c,d in product(range(-k,k+1),repeat=4):
                if a+b+c+d:continue
                r,s=-a-b,a+c
                if max(abs(r),abs(s))<=h:possible.add((r,s))
            den=2*h+4*k
            p=F(2*h,den)
            formula={(r,s) for r,s in product(range(-h,h+1),repeat=2)
                        if t.feasible(2,p,F(r,den),F(s,den))}
            self.assertEqual(possible,formula)

    def test_open_sets(self):
        def curve(up):
            return {x:dict(low=-F(1),high=F(z)) for x,z in zip(t.KNOTS,up,strict=True)}
        self.assertEqual(t.crossings(curve((0,0,0,0)),0),[])
        self.assertEqual(t.crossings(curve((1,0,1,-1)),0),
                         [(F(),F(1,3),True,False),(F(1,3),F(3,4),False,False)])
        self.assertEqual(t.crossings(curve((-1,1,1,1)),0),[(F(1,6),F(1),False,True)])
        self.assertEqual(t.crossings(curve((1,1,1,1)),0),[(F(),F(1),True,True)])

    def test_combined_upper_bounds(self):
        u=t.Line(F(),F(1),F(0),F(0),{'Short':F()})
        r=t.Line(F(1),F(-1),F(0),F(0),{'Short':F()})
        book=[t.Unit((),0,(),(),{},dict.fromkeys(t.CELLS,v)) for v in (u,r)]
        w=[F(1)]+[F()]*(len(t.SIDES)-1)
        self.assertEqual(t.priced(book,w,True)[0],v.HALF)
        self.assertEqual(t.priced(book,w,False)[0],1)
