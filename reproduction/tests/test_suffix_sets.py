import unittest
from fractions import Fraction
from itertools import product
from analysis import suffix_sets as a


class Sets(unittest.TestCase):
    def test_ratios(self):
        self.assertEqual(a.example(),[["7","1","7"],["8","1","8"]])
        for x in product((1,2,3),repeat=4):
            u,v,r=a.odds(*x)
            self.assertEqual(u/(7*v),r/7)
            self.assertGreater(u/(7*v),Fraction(1,7))
        with self.assertRaises(ValueError):a.odds(1,1,0,1)

    def row(self,success,flags=(),g=1):
        w=tuple(int(v in success) for v in a.base.MASS)+(0,1)
        mask=tuple(int(v in flags) for v in (*a.base.MASS,"R","O"))
        return a.base.Row("single",0,0,0,0,0,g,w,mask)

    def test_intersection(self):
        sample=[self.row(items) for items in ([252,36],[36],[252],[0],[9],[18],[72],[216],[144])]
        sample[-1]=self.row([144],g=0)
        p=a.panel(sample)
        self.assertEqual([p[k] for k in ("both","forward_only","reverse_only","neither")],[1,1,1,5])
        self.assertEqual(p["miss"],[6,5,5,3,2,1,0])
        self.assertEqual(p["positive"],[5]*5)

    def test_eligibility(self):
        self.assertEqual(a.inspect(self.row([144],[144],0))[2],[0,0,0,0,1])
        self.assertEqual(a.inspect(self.row([216],[216]))[2],[0,0,1,0,1])
        self.assertEqual(a.inspect(self.row([288],["O"]))[2],[1,1,1,0,1])
        self.assertEqual(a.inspect(self.row([279,270],[270]))[2],[0]*5)
