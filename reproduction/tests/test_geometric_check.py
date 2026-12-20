from collections import Counter
import unittest

try:
    import numpy
    from rerun.geometric_check import compare
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    numpy=None


@unittest.skipIf(numpy is None,'Requires NumPy')
class Development(unittest.TestCase):
    def test_value_and_accuracy(self):
        def metric(x):
            return int(x),int(int(x)==10),int(x=='10')
        def record(x,token=1):
            return dict(tokens=[token,2],generated=2,pred=x)
        t=dict(full=Counter(),exceptions=[])
        compare(t,'full',record('8'),record('9'),True,.999,[0,0],metric)
        self.assertEqual(t['exceptions'][0]['changed'],['text','value'])
        self.assertEqual(t['full']['grade'],0)
        compare(t,'full',record('10'),record('010'),True,.998,[1,0],metric)
        self.assertEqual(t['exceptions'][1]['changed'],['text','exact'])
        self.assertEqual(t['full']['min_cosine'],.998)
        compare(t,'full',record('10'),record('8',3),False,.999,[1,1],metric)
        self.assertEqual(t['full']['first'],1)
        self.assertEqual(t['full']['grade'],1)
        self.assertEqual(t['full']['value'],2)
        self.assertEqual(t['full']['comparisons'],3)
        with self.assertRaises(AssertionError):
            compare(t,'full',record('7'),record('8',2),True,.999,[1,2],metric)
