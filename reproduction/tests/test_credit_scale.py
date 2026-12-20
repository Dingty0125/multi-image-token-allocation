"""Threshold integration, common cutoffs, grade freedom and group weights."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from analysis import credit_scale as m

class CreditScaleTest(TestCase):
    def test_common_threshold(self):
        # First passes C only below the cut, second only above. No shared cutoff gains two.
        rows=[(0,(0,F(1,2),F(1,2)),(0,0,0),0),(1,(F(1,2),1,1),(0,0,0),1)]
        answer=m.sensitivity(rows,"records",scale=2)
        self.assertEqual(answer["minimum"]["C"],"1")
        self.assertEqual(answer["maximum"]["C"],"1")
        self.assertEqual(answer["errors"],1)
        self.assertEqual(answer["measured"]["C"],"1")
        self.assertEqual(answer["maximum"]["threshold"],"1/2")

    def test_joint_assignments(self):
        for bits,flags in product(m.BIN,repeat=2):
            a,b=m.alternatives(bits,flags)
            allowed=[z for z in m.BIN if all(f or x==y for x,y,f in zip(bits,z,flags))]
            def grade(triple):
                o,z,h=triple
                return 2*max(0,min(z,h)-o)-max(0,h-o)
            self.assertEqual(grade(a),min(map(grade,allowed)))
            self.assertEqual(grade(b),max(map(grade,allowed)))
            self.assertIn(a,allowed)
            self.assertIn(b,allowed)

    def test_grouping(self):
        a=(0,(0,1,1),(0,0,0),0)
        b=(2,(0,0,1),(0,0,0),0)
        self.assertEqual(m.sensitivity([a,a,a,b],"components")["measured"]["C"],"0")
        self.assertEqual(m.sensitivity([a,a,a,b],"records")["measured"]["C"],"50")

    def test_prefer_nonzero_gain_for_tie(self):
        rows=[(0,(0,1,F(1,2)),(0,0,0),0),(0,(0,0,F(1,2)),(0,0,0),0)]
        out=m.sensitivity(rows,"records")
        self.assertEqual(out["exact"]["G"],"0")
        self.assertEqual(out["maximum"]["G"],"100")
        self.assertEqual(out["free_maximum"]["G"],"100")
        self.assertEqual(out["free_maximum"]["threshold"],"1/2")

    def test_every_rational_grade_and_mark(self):
        grid=[F(0),F(1,3),F(2,3),F(1)]
        for y in product(grid,repeat=3):
            for flags in ((0,0,0),(1,1,0),(0,1,1),(1,1,1)):
                ans=m.sensitivity([(0,y,flags,0)],"records",scale=1)
                values=[]
                for t in grid[1:]:
                    options=[(0,1) if f else (int(v>=t),) for f,v in zip(flags,y)]
                    for o,z,h in product(*options):
                        values.append(2*max(0,min(z,h)-o)-max(0,h-o))
                self.assertEqual((F(ans["free_minimum"]["C"]),F(ans["free_maximum"]["C"])),
                                 (min(values),max(values)))
