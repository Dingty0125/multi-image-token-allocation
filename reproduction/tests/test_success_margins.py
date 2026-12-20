import unittest
from itertools import combinations_with_replacement,combinations,product
from collections import defaultdict
from analysis import success_margins as g


def key(t,order):
    axes={(0,1)}
    for k in range(1,order+1):
        axes.update(combinations(range(4),k))
    arr=list(zip(product((0,1),repeat=4),t))
    return tuple(sum(w for a,w in arr if tuple(a[i] for i in j)==v) for j in sorted(axes)
                 for v in product((0,1),repeat=len(j)))


class Summaries(unittest.TestCase):
    def test_small(self):
        # Enumerate all count vectors for a four-request panel. One representative per fibre suffices.
        for order in (1,2,3):
            groups=defaultdict(list)
            for seq in combinations_with_replacement(range(16),4):
                t=tuple(seq.count(i) for i in range(16))
                groups[key(t,order)].append(t)
            for k,group in groups.items():
                found=g.solve(group[-1],order)
                for label,j in zip(g.NAMES,(-1,6,5,7,4)):
                    values=[t[6]-t[5] if j<0 else t[j] for t in group]
                    for (v,w),opt in zip(found[label],(min(values),max(values))):
                        self.assertEqual(v,opt)
                        self.assertIn(w,group)

    def test_paired_ambiguity(self):
        # On B,O,M split parity, C is a copy of B.
        a,b=([0]*16 for _ in range(2))
        for i,(x,y,m,c) in enumerate(product((0,1),repeat=4)):
            if x==c:(a,b)[(x+y+m)%2][i]=1
        self.assertEqual(key(a,2),key(b,2))
        self.assertNotEqual(g.targets(a)[0],g.targets(b)[0])
        self.assertLess(g.solve(tuple(a),2)['net'][0][0],g.solve(tuple(a),2)['net'][1][0])

    def test_triple_ambiguity(self):
        a=tuple(sum(z)%2 for z in product((0,1),repeat=4))
        out=g.solve(a,3)
        self.assertEqual([v for v,w in out['net']],[0,0])
        for k in g.NAMES[1:]:
            self.assertEqual([v for v,w in out[k]],[0,1])

    def test_extreme(self):
        for order in (1,2,3):
            for t in [(0,)*16, (0,)*6+(1488,)+(0,)*9]:
                for k,v in zip(g.NAMES,g.targets(t)):
                    self.assertEqual([x for x,w in g.solve(t,order)[k]],[v,v])
