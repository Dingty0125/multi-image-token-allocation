"""Exercise selection, shared grades, suppression endpoints and exact scale."""
from collections import Counter
from itertools import product
import unittest

from analysis import mass11 as a


def placed(*indices):
    return tuple(int(j in indices) for j in range(13))


class Menu(unittest.TestCase):
    def test_choice(self):
        counts=[(0,1,11),(252,1,11),(36,1,11),(144,0,20)]
        self.assertEqual(a.order(counts,"keep")[0][0],36)
        self.assertEqual(a.order(counts,"total")[0][0],144)
        self.assertEqual(a.order(counts+[(144,1,11)],"keep")[0][0],144)
        values=(0,288,18,279)
        self.assertEqual(a.action_indices(values,0),(0,10,2))
        self.assertEqual(a.action_indices(values,1),(0,10,9))
        with self.assertRaises(AssertionError):
            a.choose([a.Row("single",0,1,0,1,0,1,placed(a.O),placed())])

    def test_shared(self):
        settings=(144,252,252,144)
        y=placed(a.O)
        f=placed(a.B,a.Q,a.O)
        fixed=a.envelope(y,f,settings,0,1)
        varying=a.envelope(y,f,settings,0,None)
        self.assertEqual(fixed["144.kept"],(0,0,1))
        self.assertEqual(varying["144.kept"],(0,0,0))
        self.assertEqual(varying["111.miss"],(0,0,0))
        self.assertEqual(fixed["total-252.hits"],(0,0,0))
        self.assertEqual(fixed["maximum.forfeit"],(0,0,0))
        self.assertEqual(fixed["maximum.rescued"],(0,0,1))
        self.assertEqual(varying["maximum.rescued"],(0,0,0))
        self.assertEqual(varying["remaining"],(1,0,1))
        self.assertEqual(varying["101-maximum.kept"],(0,-1,0))

    def test_directions(self):
        for k in range(11):
            if k in (a.Q,a.B):continue
            z=a.metrics(placed(k,a.O),(0,36,0,288),0,1)
            self.assertEqual(z["maximum.rescued"],1)
            self.assertEqual(z["end_only"],int(k in (0,10)))
            self.assertEqual(z["reverse_only"],int(k<a.B))
            self.assertEqual(z["need_stronger"],int(k>a.Q))
            self.assertEqual(z["need_weaker"],int(a.B<k<a.Q))
            self.assertEqual(z["same_direction"],int(k>a.B))
        z=a.metrics(placed(0,10,a.O),(0,36,0,288),0,1)
        self.assertEqual(z["both_ends_only"],1)
        self.assertEqual(z["reverse_only"],0)

    def test_grade_consistency(self):
        r=dict(preview=[.5,.5],slot=0,iteration=1,minimum=5,consensus=7)
        r["primary"]=dict(score=[1]*18,votes=[7]*18,length=[1]*18,first=[0]*18,tie=[0]*18,cap=[0]*18)
        self.assertEqual(a.projection(r),((1,)*13,(0,)*13))
        r["primary"]["votes"][1]=0
        with self.assertRaises(AssertionError):a.projection(r)
        r["primary"]["votes"][1]=7
        r["primary"]["tie"][1]=1
        with self.assertRaises(AssertionError):a.projection(r)

    def test_law(self):
        for groups in (((1,0,2),(0,2)),((-1,-3,0),(0,),(1,-1)),((1,1),(2,))):
            total=sum(map(sum,groups))
            law=Counter(map(sum,product(*(u for u in groups for _ in u))))
            b=a.simultaneous([Counter(g) for g in groups],[total,min(0,total),max(0,total)])
            self.assertEqual(b["total"],sum(law.values()))
            self.assertEqual(b["sign"],0)
            for key,r in (("through",b["radius"]),("below",b["radius"]-1)):
                self.assertEqual(b[key],sum(n for v,n in law.items() if abs(total-v)<=r))
            self.assertTrue(160*b["below"]<159*b["total"]<=160*b["through"])
        self.assertEqual(a.simultaneous([Counter({-1:7})],[-7,-7,-1])["sign"],-1)
        self.assertEqual(a.simultaneous([Counter({1:7})],[7,1,7])["sign"],1)


if __name__=="__main__":unittest.main()
