"""Independent exact checks against complete attention rows and graph components."""
from fractions import Fraction as F
from itertools import product
from math import gcd
import unittest
from controls import four_widths as w
from controls.curves import Head, splits


class FourWidths(unittest.TestCase):
    def test_limits(self):
        for h in (False,0,.5,-4):
            with self.assertRaises(ValueError):
                w.size(h)
        for j in (0,5,1.5):
            with self.assertRaises(ValueError):
                w.layout(1,j)
        for bits in ([1,1],[1,1,1,2]):
            with self.assertRaises(ValueError):
                w.witness(1,0,bits)

    def test_all_grades(self):
        self.assertEqual(w.grades(1)['distinct_paths'],81)
        self.assertEqual(w.grades(3)['configurations'],256)

    def test_actual_grid(self):
        h=12
        self.assertEqual(len(list(w.baseline(h))),965)
        self.assertEqual(w.additional(h),[(48,132),(60,120),(72,108),(84,96)])
        self.assertEqual(w.recovery(h)['ranks'],[4,3,2,1,0])

    def test_ordinary_full_grid(self):
        h=1
        head=Head([1]*32,[1]*32)
        for task in (0,1):
            base=w.witness(h,task,[0]*4)
            target=[head.forward(base,i,k) for i,k in w.baseline(h)]
            for bits in product((0,1),repeat=4):
                witness=w.witness(h,task,bits)
                actual=[head.forward(witness,i,k) for i,k in w.baseline(h)]
                self.assertEqual(actual,target)
                for j in range(1,5):
                    u=8*j
                    curve=[head.forward(witness,i,k) for i,k in splits(u)]
                    self.assertTrue(all(a<b for a,b in zip(curve,curve[1:])))
                    self.assertLess(curve[0],0)
                    self.assertGreater(curve[-1],0)
                    m=head.forward(witness,4*j,4*j,F(7,4),F(1,4))
                    c=head.forward(witness,7*j,j,F(4,7),F(4))
                    self.assertNotEqual(m,0)
                    self.assertEqual(m>0, task==0)
                    self.assertEqual(c, F(-4+6*bits[j-1],100))

    def test_widths(self):
        for h in (1,2,3,5):
            z=w.recovery(h,True)
            for x in range(8*h-1,32*h+1):
                self.assertEqual(x in z['identified'],h%gcd(8*h,x)==0)
                self.assertEqual(x in z['unresolved'],h%gcd(8*h,x)!=0)

    def test_all_aligned_budgets_together(self):
        # Dense and every nonempty multiple of eight up to dense still miss row one.
        n=384
        head=Head([1]*n,[1]*n)
        obs=[(i,k,0) for i in range(n+1) for k in range(n+1) if i+k>0 and (i+k)%8==0]
        self.assertEqual(len(obs),18528)
        fitted=head.fit(obs)
        rows=w.forms(fitted,12)
        self.assertEqual(fitted.free,7)
        self.assertEqual([bool(v) for v in rows],[True,False,True,False])
        self.assertEqual(w.rank(rows),1)
        alt=fitted.values(range(1,8))
        y=w.fast(head,alt)
        self.assertTrue(all(y(i,k)==0 for i,k,_ in obs))
        first=w.layout(12,1)
        self.assertNotEqual(y(*first['M']),y(*first['C']))
        unique=head.fit(obs+[(84,96,y(84,96))])
        self.assertEqual(w.rank(w.forms(unique,12)),0)


if __name__=='__main__':
    unittest.main()
