"""Layout intersections are sharp even when flagged positions differ."""
from itertools import product
from unittest import TestCase
from analysis.dense_agreement import agreement, ranges


class TestCommonSplit(TestCase):
    def test_all_two_coordinate_profiles(self):
        values=list(product((0,1),repeat=2))
        for v in product(values,repeat=4):
            x,y=({i:a for i,a in enumerate(t)} for t in (v[:2],v[2:]))
            b=agreement(x,y)
            seen=set()
            for bits in product((0,1),repeat=4):
                raw=[e if flag else val for (val,flag),e in zip(v,bits,strict=True)]
                seen.add(tuple(i for i in (0,1) if raw[i] and raw[i+2]))
            self.assertEqual(tuple(b['observed']),tuple(i for i in (0,1) if v[i][0] and v[i+2][0]))
            self.assertEqual(set(b['forced']),set.intersection(*map(set,seen)))
            self.assertEqual(set(b['possible']),set.union(*map(set,seen)))
            self.assertIn(tuple(b['forced']),seen)
            self.assertIn(tuple(b['possible']),seen)

    def test_conflicting_uncertainties(self):
        self.assertEqual(agreement({1:(1,1),2:(0,0)},{1:(0,0),2:(1,1)})['possible'],[])
        self.assertEqual(agreement({1:(0,1)},{1:(0,1)})['possible'],[1])
        with self.assertRaises(AssertionError):agreement({1:(0,0)},{2:(1,1)})

    def test_runs(self):
        self.assertEqual(ranges([]),[])
        self.assertEqual(ranges([2,3,8,9,11]),[[2,3],[8,9],[11,11]])
        self.assertEqual(ranges([4,8,16,20,24],4),[[4,8],[16,24]])
        with self.assertRaises(AssertionError):ranges([3,1])
        with self.assertRaises(AssertionError):ranges([1,1])
