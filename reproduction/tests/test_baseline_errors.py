"""Check the relation between baseline errors and retained corrections."""
import unittest
from collections import Counter
from itertools import product
from analysis import baseline_errors as a


class Errors(unittest.TestCase):
    def test_cells(self):
        for b,o,r,c,u in product((0,1),repeat=5):
            y=[0]*13
            y[a.base.B],y[a.base.O],y[a.base.R],y[10],y[0]=b,o,r,c,u
            results=a.net(y,10)
            for arm,z in (("keep",c),("maximum",max(b,u,c))):
                self.assertEqual(results["gain",arm],(z-r) if o and not b else 0)
                self.assertEqual(results["both_wrong",arm],(z-r) if not o and not b else 0)
                self.assertEqual(results["errors",arm],max(b,z)-max(b,r))
                self.assertEqual(results["all",arm],z-r)

    def test_one_b_grade(self):
        # Changing B may remove eligibility and make Any correct. It
        # cannot create a correction of a B error by selecting B itself.
        y=[0]*13
        y[a.base.O]=1
        f=[0]*13
        f[a.base.B]=1
        choices=a.possibilities(y,f,10)
        self.assertEqual(len(choices),2)
        self.assertEqual({d["all","maximum"] for d in choices},{0,1})
        for k in ("errors","gain","both_wrong"):
            self.assertEqual({d[k,"maximum"] for d in choices},{0})

    def test_two_competitors(self):
        y=[0]*13
        y[a.base.O]=1
        flags=[int(j in (10,a.base.R)) for j in range(13)]
        vals=a.possibilities(y,flags,10)
        self.assertEqual(Counter(d["gain","keep"] for d in vals),{-1:1,0:2,1:1})
        self.assertEqual([d["gain","keep"] for d in vals],[d["gain","maximum"] for d in vals])

    def test_paired_draw(self):
        # Each occurrence of a sampled pair has the same grade assignments.
        from analysis.photo_pool import law
        pairs=[[(-1,2),(2,-2),(0,1)],[(0,2),(3,1)]]
        scores=[[min(row) for row in group] for group in pairs]
        got=law([Counter(t) for t in scores])
        direct=Counter()
        for ix in product(range(3),repeat=3):
            for jx in product(range(2),repeat=2):
                actual=min(sum(assignment[i] for i in ix)+sum(assignment[3+j] for j in jx)
                           for assignment in product(*pairs[0],*pairs[1]))
                direct[actual]+=1
        self.assertEqual(got,direct)
        self.assertGreater(direct[0],0)

    def test_measured(self):
        s=a.analyze()
        e=s["panels"]["evaluation"]
        self.assertEqual(e["n"],dict(all=3132,gain=391,both_wrong=822,errors=1213,correct=1919))
        self.assertEqual([e["hits"][k]["errors"] for k in a.ARMS],[0,450,611,583,391,704])
        for k,threshold,lower,upper in (("keep","43/29",-16,68),("maximum","159/38",76,250)):
            v=e["contrasts"][k]
            self.assertEqual(v["break_even"],threshold)
            self.assertEqual([v["errors"]["low"],v["errors"]["high"]],[lower,upper])
            count=s["resampling"]["total"]
            z=s["resampling"]["comparisons"][k]["universal"]
            l,h=z["joint"]
            self.assertTrue(0<=l<=h<=count)
            if k=="keep":
                self.assertGreater(10000*l,9998*count)
            else:
                self.assertLess(100*h,55*count)
                self.assertGreater(100*l,54*count)
