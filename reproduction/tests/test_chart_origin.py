"""Test ratio estimators with changes in stratum counts under paired resampling."""
import unittest
from analysis import chart_origin as a
try:
    import numpy as np
except ModuleNotFoundError:
    np=None


class Labels(unittest.TestCase):
    def test_labels(self):
        m=a.metadata()
        self.assertEqual(m['distinct_texts'],783)
        self.assertEqual(m['distinct_normalized'],780)
        self.assertEqual(m['mixed_candidates'],61)
        self.assertEqual([m['labels'].count(x) for x in [[1,1],[1,0],[0,1],[0,0]]],
                         [241,56,65,37])

    @unittest.skipIf(np is None, 'requires NumPy')
    def test_ratios(self):
        labels=np.array([[1,1],[1,0],[0,0]])
        effects=np.array([[[1],[1]],[[0],[1]],[[0],[0]]])
        counts=np.array([[1,1,1],[0,2,1],[1,2,0],[0,3,0]])
        values=a.ratios(counts,labels,effects)
        self.assertTrue(np.allclose(values,
            [[2/3,1/3,1/3],[0,1/2,-1/2],[1/2,1,-1/2],[0,1,-1]]))
        with self.assertRaises(ValueError):
            a.ratios(np.array([[1,0,0]]),labels,effects)

    @unittest.skipIf(np is None, 'requires NumPy')
    def test_order(self):
        m=a.metadata()
        obj=a.orders.read(a.orders.DATA/'obtest3.json.gz')
        for field in ('score','exact'):
            scores=a.values(obj,m,field)
            self.assertTrue(np.array_equal(scores[:,:,0]-scores[:,:,1],scores[:,:,2]))
            ref=a.orders.scores(obj,field)
            for j,col in enumerate(a.FIELDS):
                if col in ref:
                    self.assertTrue(np.allclose(scores[:,:,j].mean(axis=1),ref[col]))
            w=scores.mean(axis=0)
            self.assertEqual(w.shape,(2,8))
        obj['examples'][0]['source']=1
        with self.assertRaises(AssertionError):
            a.values(obj,m,'score')


if __name__=='__main__':
    unittest.main()
