import unittest
from itertools import product
from analysis.credit_turnover import partition,class_scores


class CreditTest(unittest.TestCase):
    def test_exhaustive(self):
        for row in product((0.,.5,1.),repeat=8):
            a,b=row[:4],row[4:]
            k,s,e=partition(a,b)
            z=[0.,0.]
            for t in (.5,1.):
                u=[r[0]<t<=r[3] for r in (a,b)]
                h=[p*((r[1]>=t)-(r[2]>=t)) for p,r in zip(u,(a,b))]
                z[int(not all(u))]+=(h[1]-h[0])/2.
            self.assertEqual((s,e),tuple(z))
            if k=="overlap":
                self.assertLess(max(a[0],b[0]),min(a[3],b[3]))

    def test_matches_and_crossings(self):
        gain=(0,0,.5,.5)
        neutral=(0,0,0,.5)
        shifted=(.5,0,0,1.)
        blank=(0,0,0,0)
        a,b=[class_scores([(1,i,shifted),(1,j,blank)]) for i,j in ((gain,neutral),(neutral,gain))]
        for r in (a,b):
            self.assertEqual(r["estimate"]["E"],.25)
            self.assertEqual(r["estimate"]["S"],0.)
        self.assertEqual(a["estimate"]["disjoint"],.25)
        self.assertEqual(b["estimate"]["low_only"],.25)
        self.assertEqual(a["estimate"]["once"],b["estimate"]["twice"])
        self.assertEqual(a["estimate"]["twice"],b["estimate"]["once"])

    def test_partial_overlap_and_group_weighting(self):
        first=(0,0,1,.75)
        second=(.5,1,0,1)
        self.assertEqual(partition(first,second),("overlap",.5,.75))
        r=class_scores([(0,first,second)]+[(1,first,first)]*5)
        self.assertEqual(r["estimate"]["twice"],.625)
        self.assertEqual(r["estimate"]["once"],0.)
