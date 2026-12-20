import unittest
from itertools import combinations_with_replacement,product
from collections import defaultdict
from analysis.onset_release import analyze,possibilities,linked
from analysis.width_links import signed_bounds


class MatchedRelease(unittest.TestCase):
    def test_cells(self):
        # Enumerate multisets of paired cells directly, without permuting histograms.
        for n in range(5):
            options=defaultdict(set)
            for cells in combinations_with_replacement(product(range(4),repeat=2),n):
                a=tuple(sorted(i for i,j in cells))
                b=tuple(sorted(j for i,j in cells))
                d=n-sum(i==j for i,j in cells)
                options[a,b].add((d,cells.count((1,2))-cells.count((2,1))))
            for (a,b),v in options.items():
                self.assertEqual(possibilities(a,b),v)
                t=[z for _,z in v]
                self.assertEqual((min(t),max(t)),signed_bounds(n,n,n,a.count(1),b.count(2),a.count(2),b.count(1)))

    def test_display(self):
        t=analyze()
        self.assertEqual(t["pooled_extremes"],[[4,65],[17,65]])
        item=t["per_pair"]
        self.assertEqual((item["gain_pairs"],item["moved"],item["observed"]),(77,90,23))
        self.assertEqual(item["margins"],list(range(21,26)))
        self.assertEqual(item["pooled_movement"],item["margins"])
        self.assertEqual(item["pair_movement"],[23,24])

    def test_empty_and_bad_panels(self):
        q=[["a","b",288,0,0,0,0]]
        self.assertEqual(linked(q,q)["margins"],[0])
        v=[["a","b",288,0,0.9,0,1]]
        with self.assertRaises(ValueError):linked(v,v)
        with self.assertRaises(ValueError):possibilities([1],[1,3])
        with self.assertRaises(ValueError):possibilities([0]*9,[3]*9)
