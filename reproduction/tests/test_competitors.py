"""Exhaustive bounds over a feasible category per output and a separate graded classifier."""
import unittest
from itertools import product
try:
    import numpy as np
    from analysis import competitors as a
    from rerun.competitors import classify
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    np=None


def manual(m,c):
    d=int(m=='T')-int(c=='T')
    r=int(c=='R')-int(m=='R')
    u=int(c=='U')-int(m=='U')
    return d,r,u,r-u


@unittest.skipIf(np is None,'numpy')
class CompetitorTests(unittest.TestCase):
    def test_all_assignments(self):
        for m,c in product('TRU',repeat=2):
            for left,right in product(range(2),repeat=2):
                vals=np.asarray([manual(q,w) for q,w in product('TRU' if left else m,'TRU' if right else c)])
                obs=a.pieces(m,c,left,right)
                np.testing.assert_array_equal(obs[1],manual(m,c))
                np.testing.assert_array_equal(obs[[0,2]],np.vstack((vals.min(0),vals.max(0))))

    def test_change(self):
        for l,r,h,j in product('TRU',repeat=4):
            row=dict(score='UU'*3+h+j+l+r+'UU'*2,cap=[int(i==8) for i in range(14)],
                     tie=[int(i==7) for i in range(14)])
            y=a.contrasts(row,'score')[:,8:12]
            full=[np.array(manual(h,t))-manual(u,r) for t,u in product('TRU',repeat=2)]
            np.testing.assert_array_equal(y[1],np.asarray(manual(h,j))-manual(l,r))
            np.testing.assert_array_equal(y[[0,2]],np.stack([np.min(full,axis=0),np.max(full,axis=0)]))

    def test_reference(self):
        a0,a1=[dict(totals=[s]) for s in ['8,300','8000']]
        def check(s):return classify('cord',s,a0,a1)
        self.assertEqual(check(' IDR 8300 '),['T','U',0])
        self.assertEqual(check('8000'),['R','R',0])
        self.assertEqual(check('82.10'),['U','U',0])
        self.assertEqual(check('unsure'),['U','U',1])
        lab=lambda v:dict(label=v,answers=[v]*10)
        self.assertEqual(classify('photo','two',lab('2'),lab('3')),['T','U',0])

    def test_verdict(self):
        def x(lo,hi):return dict(sim_lo=lo,sim_hi=hi)
        z={'f1.D':x(-.2,-.1),'n4.D':x(.1,.2),'n4-f1.D':x(.25,.4),
           'n4.r-u':x(.1,.2),'f1.r-u':x(.2,.3),'n4-f1.r':x(.2,.3),'n4-f1.u':x(-.1,.1)}
        self.assertTrue(a.decision(z,'f1')['prediction'])
        z['f1.r-u']=x(0,.3)
        self.assertFalse(a.decision(z,'f1')['prediction'])
        self.assertTrue(a.decision(z,'f1')['reversal'])


if __name__=='__main__':unittest.main()
