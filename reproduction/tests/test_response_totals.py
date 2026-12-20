import unittest
from itertools import product
from analysis import response_totals as v
from rerun.response_totals import classify


class Totals(unittest.TestCase):
    def test_values(self):
        self.assertEqual([classify(t,124500,83200) for t in
                          ('Rp 1.245','832.00','none','120')],[1,2,0,0])
        self.assertEqual(classify('1,245',124500,124500),3)
        self.assertEqual(classify('other',124500,124500),0)

    def test_table(self):
        inputs=list(product(range(4),repeat=4))
        out=v.gain(inputs)
        self.assertEqual(out['all']['n'],64)
        for k in ['alternative','unmatched']:
            self.assertEqual(out[k]['n'],32)
            self.assertEqual(out[k]['net'],0)
            for h in ('neither','both','C_only','M_only'):self.assertEqual(out[k][h],8)
        self.assertEqual(v.gain([[2,1,2,1],[0,0,3,3],[1,1,0,1]])['alternative']['net'],1)

    def test_intersection(self):
        positive=[2,2,1,1,2,1,2,1]
        negative=[2,1,2,1,2,2,1,1]
        for a,b,w in [(positive,positive,'forward'),(negative,negative,'backward'),
                      (positive,negative,'other')]:
            self.assertEqual(v.pattern([u==1 for u in a+b]),w)
        for k in range(16):
            x=positive*2
            if x[k]==1:continue
            self.assertEqual(v.restrictions(x),(True,True))
            x[k]=0
            self.assertEqual(v.restrictions(x),(k%4!=0,False))
        self.assertEqual(v.restrictions([0,3,3,3]*4),(False,False))
