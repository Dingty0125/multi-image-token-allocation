"""Enumerate actual menu choices and adversarial grades on small tables."""
from itertools import product
import unittest
import random

try:
    import numpy as np
    from analysis import priced_menus as p,rates,rate_limits
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    np=None


def point(values,dataset,j,d):
    tag='n'+str(j+1)
    def get(arm,i):
        return values[rate_limits.lookup(tag,arm,i)]
    paid=values[rate_limits.lookup('n'+str(j+(3 if dataset=='mp' else 2)),'B',0)]
    b=get('B',0)
    u=[get('M',i) for i in (0,1)]
    c=[get('C',i) for i in (0,1)]
    o=[get('O',i) for i in (0,1)]
    return [o[d]-b]+[q-paid for q in [u[d],c[d],o[d],max(o),max(*u,b),max(*o,*u,*c,b)]]


@unittest.skipIf(np is None,'Requires NumPy')
class TestPricedMenus(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(p.levels('photo'),[(96,96),(192,96),(288,96)])
        self.assertEqual(p.levels('cord'),p.levels('photo'))
        self.assertEqual(p.levels('mp'),[(192,384),(384,384)])

    def test_binary(self):
        for z in product((0,1),repeat=8):
            for domain in ('photo','mp'):
                for d in (0,1):
                    t=dict(slot=d,cap=[0]*49,tie=[0]*49,score=[0]*49)
                    t['score'][:7]=z[:7]
                    t['score'][14 if domain=='mp' else 7]=z[7]
                    tests,_=p.compare(t,domain,0,'score')
                    v=point(t['score'],domain,0,d)
                    self.assertEqual(tests,[[r,r,r] for r in v])

    def test_uncertain(self):
        rng=random.Random(74)
        for domain in ('photo','mp'):
            for j,_ in enumerate(p.levels(domain)):
                for t in range(16):
                    d=t%2
                    row=dict(slot=d,cap=[0]*49,tie=[0]*49,score=[rng.random() for _ in range(49)])
                    unknown=rng.sample(list(range(7*j,7*j+7)),3)+[7*(j+(2 if domain=='mp' else 1))]
                    for pos in unknown:row['cap' if rng.randrange(2) else 'tie'][pos]=1
                    result,_=p.compare(row,domain,j,'score')
                    z=row['score'][:]
                    tests=[]
                    for opts in product((0,1),repeat=4):
                        for m,q in zip(unknown,opts):z[m]=q
                        tests.append(point(z,domain,j,d))
                    self.assertEqual([v[0] for v in result],list(map(min,zip(*tests))))
                    self.assertEqual([v[2] for v in result],list(map(max,zip(*tests))))

    def test_uneven(self):
        rows=[dict(slot=1,cap=[0]*49,tie=[0]*49,score=[0]*49) for _ in range(5)]
        for j,r in enumerate(rows):
            r['group']=int(j>0)
            r['score'][6]=int(j==0)
        src=dict(dataset='mp',groups=2,examples=rows,name='example')
        _,z,t=p.matrices(src)
        self.assertEqual(z.shape,(2,14))
        self.assertEqual(t['example.192.O']['difference'],.5)
        self.assertEqual(t['example.192.O']['wins'],1)

if __name__=='__main__':unittest.main()

