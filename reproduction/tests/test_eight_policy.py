"""Exact tests of universal leaders under changes of eligibility."""
from fractions import Fraction as F
from itertools import product
from random import Random
import unittest
from analysis import eight_policy as p, eight_choices as z


def eligible(bounds,a):
    return {u for u,(lo,hi) in bounds.items() if F(lo)<=a and (hi is None or F(hi)>=a)}


def variants(v):
    y,f=v
    return tuple(product(*((0,1) if m else (u,) for u,m in zip(y,f,strict=True))))


class GradeFreedom(unittest.TestCase):
    def test_closed(self):
        self.assertEqual(p.intersect([(0,0)]),["1",None])
        self.assertEqual(p.intersect([(-2,3),(4,-6)]),["5/3","5/3"])
        self.assertEqual(p.intersect([(1,0),(4,-6)]),["1","5/3"])
        self.assertEqual(p.intersect([(-2,3)]),["5/3",None])
        self.assertIsNone(p.intersect([(-2,3),(3,-6)]))
        self.assertIsNone(p.intersect([(-1,-1)]))
        self.assertIsNone(p.intersect([(-1,0)]))
        with self.assertRaises(ValueError):p.sum_lines([])

    def test_binary_cases(self):
        # Enumerate the joint choices of grades across requests. Compute
        # the optimal set directly and intersect it over all completions.
        rng=Random(87)
        for _ in range(40):
            data=[]
            for j in range(3):
                flags=set(rng.sample(range(8),2))
                data.append((tuple(rng.randrange(2) for _ in range(8)),
                             tuple(int(k in flags) for k in range(8))))
            lines=p.sum_lines(data)
            plain=p.sum_lines([(r,(0,)*8) for r,_ in data])
            stable=p.safe(lines)
            for a in (F(1),F(7,5),F(3),F(13),F(37,2)):
                common=set(p.LABEL)
                for y in product(*(variants(v) for v in data)):
                    value=[sum(r[j]*(a if r[0]<r[7] else 1) for r in y) for j in range(8)]
                    common &= {k for k,t in zip(p.LABEL,value,strict=True) if t==max(value)}
                self.assertEqual(eligible(stable,a),common)
                self.assertLessEqual(common,eligible(p.safe(plain),a))

    def test_no_fixed_winner(self):
        all_grades=(1,)*8
        self.assertEqual(p.safe(p.sum_lines([(all_grades,all_grades)])),{})
        self.assertEqual(p.safe(p.sum_lines([(all_grades,(0,)*8)])),
                         {k:["1",None] for k in p.LABEL})

    def test_recorded_panels(self):
        a=z.load(z.ROOT,"factor/fxtext7","text",226)
        u=z.load(z.ROOT,"hint/hteval7","hint",174)[::4]
        parts={k:z.tabulate(rows,k) for k,rows in (("two",a),("U",u))}
        r=z.combine(parts,["two","U"])
        records=[(y,f) for k,rows in (("two",a),("U",u)) for _,_,y,f in z.sample(rows,k)]
        self.assertEqual(p.sensitivity(records,r)["universal"],
                         {"101":["1","61/18"],"111":["79/7",None]})


if __name__=="__main__":
    unittest.main()
