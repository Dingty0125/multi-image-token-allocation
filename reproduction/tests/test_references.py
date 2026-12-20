"""Small exhaustive checks of the answer-key sensitivity analysis."""
from itertools import product,combinations
import unittest
try:
    import numpy as np
except ModuleNotFoundError:
    np=None
if np is not None:
    from analysis import reference_inputs as data,reference_bounds as p
    from rerun import references as raw


@unittest.skipIf(np is None,'NumPy required by the original panels')
class TestReferences(unittest.TestCase):
    def test_conventions(self):
        scores=raw.scores
        self.assertEqual(scores([' none '],'NONE'),((0.,0),(1.,1)))
        self.assertEqual(scores(['none'],'no'),((.5,0),(.5,0)))
        self.assertEqual(scores(['cat'],' CAT '),((1.,1),(1.,1)))
        self.assertEqual(scores(['cat'],'  '),((0.,0),(0.,0)))
        self.assertEqual(raw.sim('cat','ctz'),0.)
        self.assertEqual(raw.sim('cat','bat'),1-1/3)
        self.assertEqual(raw.sim('ab','cdab'),.5)
        self.assertEqual(raw.sim('','z'),0.)
        self.assertRaises(AssertionError,raw.verify_extension,[''],[' '],{'similarity':[]},None)

    def test_links(self):
        text=[' bat','BAT','CAT','none','no','']
        labels=['cat','BAT']
        entry,strings=raw.classify(text,labels)
        self.assertEqual(entry['ids'],[0,0,1,2,3,4])
        self.assertEqual(entry['similarity'],[[3,2,.5]])
        self.assertEqual(raw.verify_extension(strings,labels,entry,None),20)
        entry['similarity']=[]
        self.assertRaises(AssertionError,raw.verify_extension,strings,labels,entry,None)

    def test_choice_probabilities(self):
        # Each of four independent donors. The two page orders can have different ties.
        for flags in product(range(2),repeat=8):
            v=[dict(questions=[dict(large=x,small=1-x) for x in flags[j:j+4]]) for j in (0,4)]
            for i in range(4):
                s=p.weights(v,i,list(range(48)),48)
                expected={}
                for d in (0,1):
                    for donor,z in enumerate((0,4,-2,-2)):
                        j=data.INDEX[d,'s','one'+str(flags[d*4+(donor^i)])]
                        expected[j]=expected.get(j,0)+z//2
                self.assertEqual(s['s.one.H-M'],{j:x for j,x in expected.items() if x})
                self.assertEqual(p.weights(v,i,[0]*48,1)['7.ratio.H-M'],{})

    def test_bounds(self):
        # Arbitrary and monotone extrema over every joint grade assignment.
        D=data.SCALE
        sim=[[D,D//2,0],[D//2,D,0],[0,0,D]]
        for x,y in product(range(-2,3),repeat=2):
            co=(x,y,-x-y)
            dot=lambda u:sum(a*b for a,b in zip(co,u,strict=True))
            for g in product([0,D//2,D],repeat=2):
                init=(*g,0)
                v,extend,one,replace=p.range_for(dict(enumerate(co)),init,[D,D,0],sim,False)
                self.assertEqual(v,dot(init))
                for lo,limits in [(init,extend),((0,0,0),replace)]:
                    z=[dot(a) for a in product([lo[0],D],[lo[1],D],[0])]
                    self.assertEqual((v-min(z),max(z)-v),limits)
                menu=[v]+[dot([max(g[j],s[j]) for j in (0,1)]+[0]) for s in sim]
                self.assertEqual((v-min(menu),max(menu)-v),one)

    def test_coupling(self):
        D=data.SCALE
        score=data.fixed(1-1/3)
        matrices=[[D,score],[score,D]]
        w={0:8,1:-8}
        x=p.range_for(w,[0,0],[D,D],matrices,False)
        self.assertEqual(x[1],(8*D,8*D))
        self.assertEqual(x[2],(8*(D-score),8*(D-score)))
        y=p.range_for(w,[0,0],[D,D],matrices,True)
        self.assertEqual(y[2],y[1])

    def test_budget(self):
        D=data.SCALE
        rows=[(1,0),(0,0),(1,1),(0,1),(0,1),(0,1),(0,0),(0,1)]
        sim=[[D,0],[0,D]]
        for coef in [8,-8]:
            records=[p.range_for({0:coef,1:-coef},[a*D,b*D],[D,D],sim,True) for a,b in rows]
            res,values=p.reduce(records,range(9),range(2))
            self.assertEqual(sum(values)/2,res['est'])
            for j,rule in enumerate(('extend','one','replace'),1):
                for k in range(9):
                    actual=res['threats'][rule]['at'][str(k)]
                    vals=[sum(v[0]+(s*v[j][(s+1)//2] if i in subset else 0)
                              for i,v in enumerate(records))/(8*p.DIV)
                          for s in (-1,1) for subset in combinations(range(8),k)]
                    self.assertEqual(actual,[min(vals),max(vals)])
            self.assertEqual(res['threats']['remove']['at']['1'],sorted(values))
            self.assertEqual(res['threats']['remove']['first'],1)

    def test_sign(self):
        self.assertEqual(p.critical(1,[1,-1],[1,3]),1)
        self.assertEqual(p.critical(-1,[-1,-3],[-1,0]),1)
        self.assertEqual(p.critical(0,[0,-4],[0,4]),0)
        self.assertIsNone(p.critical(1,[1,1],[1,1]))
        for x in (0.,.5, .8, 1.,1-1/3):
            self.assertEqual(data.fixed(x)/data.SCALE,x)
        self.assertRaises(AssertionError,data.fixed,.25)
        self.assertRaises(AssertionError,data.fixed,float('nan'))

    def test_unattainable_tie(self):
        # One addition cannot hurt a perfect positive class when the negative is blank.
        D=data.SCALE
        v=p.range_for({0:8,1:-8},[D,0],[D,0],[[D,0],[0,D]],False)
        z,_=p.reduce([v]*4,range(5),[0])
        first=lambda k:z['threats'][k]['first']
        self.assertIsNone(first('one'))
        self.assertIsNone(first('extend'))
        self.assertIsNone(first('remove'))
        self.assertEqual(first('replace'),4)
