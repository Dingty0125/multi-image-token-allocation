"""Enumerated limits and Hamming distances for shared and uncoupled endpoint routes."""
from itertools import product
from fractions import Fraction
import math
import random
import unittest
from analysis.route_envelope import limits,radius,comparison,directional,coupled_cues,TOL

class Routes(unittest.TestCase):
    def test_brute(self):
        r=random.Random(261217)
        for n in (1,2,3,5,6,8):
            for _ in range(12):
                base=[Fraction(r.randrange(-2,3),r.randrange(1,8)) for i in range(n)]
                other=[Fraction(r.randrange(-2,3),r.randrange(1,8)) for i in range(n)]
                vals=[(sum(m),sum(x[d] for x,d in zip(zip(base,other),m))) for m in product((0,1),repeat=n)]
                a,b=map(lambda z:list(map(float,z)),(base,other))
                d=directional(float(sum(base)))
                self.assertEqual(radius(a,b),min((k for k,x in vals if d*x<=0),default=None))
                for m in range(n+1):
                    out=limits(a,b,m)
                    for key,choose in [('full',lambda k:True),('upto',lambda k:k<=m),('exact',lambda k:k==m)]:
                        possible=[x for k,x in vals if choose(k)]
                        for actual,expected in zip(out[key],(min(possible),max(possible))):
                            self.assertAlmostEqual(actual,float(expected))

    def test_uncertainty(self):
        r=random.Random(261217)
        for n in (2,3,6):
            rows=[dict(group=int(j>0),annotated=j%2,slot=(j+int(j<n//2))%2,
                       score=[r.choice([0,.4,1]) for t in range(49)],cap=[r.randrange(2) for t in range(49)])
                  for j in range(n)]
            obj=dict(dataset='mp',groups=2,examples=rows)
            results=comparison(obj,'score',('cap',))
            for tag,ix in [('n1',0),('f1',28)]:
                values=[]
                for slots in product((0,1),repeat=n):
                    errors=sum(d!=x['annotated'] for d,x in zip(slots,rows))
                    low=0;hi=0
                    for v,(d,x) in enumerate(zip(slots,rows)):
                        w=.5 if v==0 else .5/(n-1)
                        for k,side in ((22+d,1),(24+d,-1),(ix+1+d,-1),(ix+3+d,1)):
                            if x['cap'][k]:
                                low+=w*min(side,0);hi+=w*max(side,0)
                            else:
                                low+=w*x['score'][k]*side;hi+=w*x['score'][k]*side
                    values.append((errors,low,hi))
                u=results['contrasts']['n4-'+tag+'.M-C']
                self.assertAlmostEqual(u['upto'][0],min(v[1] for v in values if v[0]<=n//2))
                self.assertAlmostEqual(u['exact'][1],max(v[2] for v in values if v[0]==n//2))

    def test_cue_algebra(self):
        rows=[dict(group=0,annotated=d,slot=d) for d in (0,1,1,0,1,0,0,1)]
        vals=[((0,0,0),(1,1,1))]*8
        for m in range(9):
            output=coupled_cues(rows,vals,m)
            self.assertEqual(output['upto'],[0,4*(m//4)])
            self.assertEqual(output['violations'],0)
        rows[1]['slot']=0
        self.assertEqual(coupled_cues(rows,vals,1)['violations'],1)

if __name__=='__main__':unittest.main()
