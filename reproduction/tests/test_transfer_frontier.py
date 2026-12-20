"""Small independent oracle, with endpoints, equal slopes, degenerate menus and signed thresholds."""
from itertools import product,combinations
from random import Random
import unittest
from fractions import Fraction as F
from analysis import transfer_frontier as p


def vertices(rows):
    return {tuple(map(sum,zip(*combo))) for combo in product(*rows)}


def cross(a,b,v,axis=0):
    if a[axis]>b[axis]:a,b=b,a
    if a[axis]<v<b[axis]:
        t=(v-a[axis])/(b[axis]-a[axis])
        return [(x*(1-t)+y*t) for x,y in zip(a,b,strict=True)]


def brute(pts,level,equality):
    values=[b for a,b in pts if a==level or (not equality and a>=level)]
    for left,right in combinations(pts,2):
        w=cross(left,right,level)
        if w:values.append(w[1])
    return (min(values),max(values)) if values else None


def last(pts,sign):
    keep=[a for a,b in pts if b*sign<=0]
    for left,right in combinations(pts,2):
        w=cross(left,right,F(0),axis=1)
        if w:keep.append(w[0])
    return max(keep,default=None)


def actual(rows,z):
    extra=z['extra']
    xy=[F(0),F(0)]
    for j,r in enumerate(rows):
        a,b=r[z['slots'][j]]
        if extra and int(extra[0])==j:
            q=F(extra[2])
            x,y=r[int(extra[1])]
            a+=q*(x-a)
            b+=q*(y-b)
        xy[0]+=a
        xy[1]+=b
    return tuple(xy)


class TestEnvelope(unittest.TestCase):
    def check(self,rows,points):
        v=vertices(rows)
        t=p.envelope(rows,{str(c):c for c in points},True)
        for direction in ('lower','upper'):
            k=int(direction=='upper')
            y=t[direction]
            bound=y['last']
            self.assertEqual(None if bound is None else F(bound['c_exact']),last(v,1-2*k))
            for x in points:
                for how in ('exact','floor'):
                    e=y['limits'][str(x)][how]
                    limits=brute(v,x,how=='exact')
                    if limits is None:self.assertIsNone(e)
                    else:
                        cu,value=actual(rows,e['witness'])
                        self.assertEqual(value,limits[k])
                        self.assertEqual(value,F(e['value_exact']))
                        self.assertEqual(cu,F(e['c_exact']))
                        self.assertGreaterEqual(cu,x)
                        if how=='exact':self.assertEqual(cu,x)
                        else:self.assertGreaterEqual(F(e['dual']),0)
                        r=1-2*k
                        self.assertEqual(r*value,sum(min(r*b-F(e['dual'])*a for a,b in row) for row in rows)+F(e['dual'])*x)

    def test_vertical(self):
        self.check([[(F(2),F(i)) for i in (-2,3,-2,1)]],[F(0),F(2),F(5)])
        self.check([[(F(1),F(1))]],[F(0),F(1),F(2)])

    def test_plateau(self):
        self.check([[(F(j),F(i)) for j,i in enumerate((-1,-1,0,1))]]*2,
                   [F(-1),F(2),F(4),F(11,2),F(6),F(7)])

    def test_randomization(self):
        y=p.envelope([[(0,-1),(1,1)]],{'test':F(3,5)})
        self.assertEqual(y['lower']['last']['c_exact'],'1/2')
        self.assertTrue(y['lower']['last']['mixed'])
        self.assertEqual(y['upper']['limits']['test']['exact']['value_exact'],'1/5')
        self.assertEqual(y['upper']['limits']['test']['floor']['value_exact'],'1')

    def test_small(self):
        rng=Random(1707)
        for _ in range(30):
            rows=[[(F(rng.randint(0,6),4),F(rng.randint(-8,8),5)) for _ in range(rng.randint(1,3))]
                  for i in range(rng.randint(1,4))]
            pts=vertices(rows)
            self.check(rows,sorted({min(pts)[0],max(pts)[0],F(0),F(4,5),F(1),F(2)}))
