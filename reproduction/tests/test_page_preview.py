import unittest
from rerun.page_onset_preview import compare


class PreviewMeans(unittest.TestCase):
    def test_same_rank(self):
        q={"signals":{"ll":{"steps":2,"scores":[-2.,-1.],
           "logp":[[-2.25,-1.75],[-1.,-1.]],"rank":[1,0]}}}
        self.assertEqual(compare(q,[-2.,-1.]),(0,0,0,0.))
        self.assertEqual(compare(q,[-3.,-1.]),(1,0,0,0.))
        self.assertEqual(compare(q,[-1.,-1.]),(1,1,0,0.))

    def test_rounding(self):
        q={"signals":{"ll":{"steps":1,"scores":[-1.,-1.],
           "logp":[[-1.00000001],[-1.]],"rank":[0,1]}}}
        self.assertEqual(compare(q,[-1.00000001,-1.])[:3],(0,0,1))
        q["signals"]["ll"]["scores"]=[-1.1,-1.]
        with self.assertRaises(AssertionError):
            compare(q,[-1.00000001,-1.])
