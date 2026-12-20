"""Tests for weighting, common cuts, sharp bounds and rate effects."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from analysis import preview_mix as m


class PreviewMix(TestCase):
    def test_groups(self):
        z=(0,0,0)
        rows=[(0,(0,1,1),z,0),(0,(0,1,1),z,1),(1,(0,0,1),z,0)]
        a,b=m.summarize(rows,"components")
        self.assertEqual(b["mass"],F(1,4))
        self.assertEqual(a["observed"][2],-F(100,3))
        self.assertEqual(b["observed"][2],100)
        self.assertEqual(m.blend(a["observed"],b["observed"],F(1,4))[2],0)
        self.assertEqual(m.summarize(rows,"records")[1]["mass"],F(1,3))

    def test_common_cut(self):
        z=(0,0,0)
        rows=[(0,(0,F(1,2),F(1,2)),z,0),(1,(F(1,2),1,1),z,1)]
        parts=m.summarize(rows,"records")
        a=m.ranges(parts,(F(1,2),))
        for name in a:
            self.assertEqual({p["C"] for p in a[name].values()},{"50"})
        self.assertEqual(a["scale"]["upper"]["cut"],"1/2")
        self.assertEqual(set(parts[1]["cuts"]),{F(1,2),1})
        with self.assertRaises(ValueError):m.summarize(rows[:1],"records")

    def test_mark(self):
        self.assertEqual(m.flagged((0,F(2,3),1),(0,0,1))[-3:],(F(2,3),)*3)
        levels=(0,F(1,3),F(2,3),1)
        for y in product(levels,repeat=3):
            for free in product((0,1),repeat=3):
                values=[m.gains(t)[2] for t in product(*(levels if a else [v] for v,a in zip(y,free)))]
                p=m.flagged(y,free)
                self.assertEqual((min(values),max(values)),(p[5],p[8]))

    def test_roots(self):
        for a,b,t in [(0,0,"all"),(2,2,"none"),(1,2,"none"),(-1,-2,"none"),
                      (0,1,"0"),(1,0,"1"),(-1,3,"1/4"),(6,-3,"2/3")]:
            self.assertEqual(m.crossing(a,b),t)
        with self.assertRaises(ValueError):m.blend((2,),(3,),F(3,2))

    def test_both_freed(self):
        rows=[(0,(0,0,1),(0,1,0),0),(1,(1,1,1),(0,0,1),1)]
        a=m.ranges(m.summarize(rows,"records"),(0,F(1,2)))
        self.assertEqual((a["joint"]["lower"]["C"],a["joint"]["upper"]["C"]),("-100","100"))
        self.assertEqual(a["recorded"]["upper"]["C"],"-50")
        self.assertEqual(a["joint"]["upper"]["q"],"0")
        self.assertEqual(a["flags"]["upper"]["cut"],"original")
