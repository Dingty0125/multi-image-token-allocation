"""Check sharpness by enumerating placements within overlapping gain sets."""
from itertools import combinations
import unittest
from analysis import width_links as a


def sets(items):
    for n in range(len(items)+1):
        yield [set(x) for x in combinations(items,n)]


class ReleasedTables(unittest.TestCase):
    def test_all_sizes(self):
        # The closed intervals contain exactly the attainable integer intersections.
        for left in range(9):
            for right in range(9):
                for k in range(max(0,left+right-8),min(left,right)+1):
                    A=range(left)
                    B=range(left-k,left-k+right)
                    for x,p in enumerate(sets(A)):
                        for y,q in enumerate(sets(B)):
                            actual={len(i&j) for i in p for j in q}
                            lo,hi=a.linked(left,right,k,x,y)
                            self.assertEqual(actual,set(range(lo,hi+1)))
                            if left==right==k:self.assertEqual((lo,hi),a.overlap(k,x,y))

    def test_signed(self):
        from itertools import product
        from analysis.width_links import signed_bounds
        # Missing positions have no label. Choose independently among three labels
        # in each available slot and tabulate the net at every feasible summary.
        for n in range(6):
            for nl in range(n+1):
                for b in range(n-nl,n+1):
                    k=nl+b-n
                    values={}
                    for l in product((0,1,-1),repeat=nl):
                        for h in product((0,1,-1),repeat=b):
                            key=(l.count(1),h.count(1),l.count(-1),h.count(-1))
                            d=sum(x if x==y else 0 for x,y in zip(l[:k],h[:k]))
                            values.setdefault(key,set()).add(d)
                    for key,S in values.items():
                        low,high=signed_bounds(nl,b,k,*key)
                        self.assertEqual(S,set(range(low,high+1)))

    def test_net_is_not_difference_of_independent_extrema(self):
        # With two places, one forward label and one reverse label on each side,
        # either both labels match or neither matches.
        self.assertEqual(a.overlap(2,1,1),(0,1))
        self.assertEqual(a.signed_bounds(2,2,2,1,1,1,1),(0,0))

    def test_actual(self):
        z=a.report()
        for field,rows in z.items():
            self.assertEqual(len(rows),12)
        p=z['score']['rktrain3.fixed']
        self.assertEqual(p['forward']['totals']['observed'],55)
        self.assertEqual(p['forward']['ranges']['group'],[8,100])
        self.assertEqual(p['forward']['ranges']['endpoints'],[22,83])
        self.assertEqual(p['forward']['ranges']['common'],[53,61])
        self.assertEqual(p['reverse']['totals']['observed'],0)
        self.assertEqual(p['reverse']['ranges']['group'],[0,1])
        self.assertEqual(p['separation']['group'],'forward')
        self.assertEqual(p['separation']['pooled'],'no separation')


if __name__=='__main__':unittest.main()
