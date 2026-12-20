import unittest
from itertools import product
from random import Random
from analysis import layouts as l


class Layouts(unittest.TestCase):
    def test_budget_matches_exhaustive(self):
        rng=Random(174)
        def one():
            x,y=rng.randint(-2,2),rng.randint(-2,2)
            return (x,y,min(x,y),max(x,y))
        for n in range(1,8):
            rows=[(rng.randrange(2),rng.randrange(2),[one(),one()]) for _ in range(n)]
            for m in range(n+1):
                out=l.aggregate(rows,m)
                values=[]
                for route in product([0,1],repeat=n):
                    if sum(d!=r[1] for r,d in zip(rows,route))>m:continue
                    for which in (2,3):
                        values.append(sum(r[2][d][which] for r,d in zip(rows,route)))
                self.assertEqual([min(values),max(values)],out['any_at_most'])

    def test_whole_contrast(self):
        coeff=l.terms(l.CONTRASTS['n4-f1'],1)
        self.assertEqual(coeff,{'n4.M14.1':1,'n4.C14.1':-1,'f1.M14.1':-1,'f1.C14.1':1})
        a=dict(score=[1,0,1,1],tie=[0,1,0,0],cap=[0,0,0,0])
        b=dict(score=[0,0,1,1],any_tie=[0,0,1,0],cap=[0,0,0,0])
        lookup={k:(j,j) for j,k in enumerate(coeff)}
        free=l.observed(a,b,lookup,'score',True)
        limited=l.observed(a,b,lookup,'score',False)
        self.assertEqual(l.partial(limited,coeff),(1,0,0,1))
        self.assertEqual(l.partial(free,coeff),(1,0,-1,2))

    def test_joint_route(self):
        # The low and high differences move together. Varying orientation between endpoints
        # would incorrectly return a nonzero bound for the change.
        cells={'n4.M14.0':1,'n4.M14.1':0,'n4.C14.0':0,'n4.C14.1':1,
               'f1.M14.0':1,'f1.M14.1':0,'f1.C14.0':0,'f1.C14.1':1}
        c={k:(v,)*4 for k,v in cells.items()}
        rows=[(0,0,[l.partial(c,l.terms(l.CONTRASTS['n4-f1'],d)) for d in [0,1]])]
        self.assertEqual(l.aggregate(rows,1)['any_at_most'],[0,0])

    def test_all_complete_overlaps(self):
        for f in sorted((l.DATA/'strength').glob('skytrain?.json.gz')):
            out=l.check(f.name[8])
            for family in out.values():
                for k,z in family['layout']['net_counts'].items():
                    y=family['layout_and_flags']['net_counts'][k]
                    self.assertEqual(z['previous'],y['previous'])
                    self.assertEqual(z['repeat'],y['repeat'])
                    for label in ('selected','any_at_most'):
                        self.assertLessEqual(y[label][0],z[label][0])
                        self.assertGreaterEqual(y[label][1],z[label][1])
