"""Exercises for the retrospective natural-question calculation."""
from itertools import product
import unittest

import numpy as np
from analysis import retrieved_controls as check


class TestRetrieved(unittest.TestCase):
    def test_fractional_cells(self):
        a = check.terms([[.25,.75,.5,1],[.5,.25,1,.75],[.75,1,0,.25]])
        np.testing.assert_array_equal(a['overall'],[.25,-.75,1])
        np.testing.assert_array_equal(a['on_gain'],[.25,-.25,0])
        np.testing.assert_array_equal(a['both'],[.25,0,0])
        np.testing.assert_array_equal(a['neither'],[.25,0,0])
        np.testing.assert_array_equal(a['only_M'],[.25,0,0])
        np.testing.assert_array_equal(a['only_C'],[0,.25,0])
        np.testing.assert_array_equal(a['outside'],[0,-.5,1])

    def test_opposite(self):
        x = check.matrix([[1,1,0,1],[0,0,1,1]])
        self.assertEqual(check.weighted(np.array([2,1]),x[:,0]),1/3)
        self.assertEqual(check.weighted(np.array([2,1]),x[:,1]),-1/3)
        with self.assertRaises(ValueError):
            check.matrix([[1,2,0,1]])

    def test_exact_corners(self):
        z = np.array(list(product([0.,.2,.75,1.],repeat=4)))
        for bits in product([False,True],repeat=4):
            free = np.tile(bits,(len(z),1))
            lo,hi = check.limits(z,free)
            cases = [check.matrix(np.where(free,c,z)) for c in product([0,1],repeat=4)]
            np.testing.assert_array_equal(lo,np.min(cases,axis=0))
            np.testing.assert_array_equal(hi,np.max(cases,axis=0))

    def test_paired_sampling(self):
        x = np.array([[.1,.1],[.3,-.2],[-.5,.15]])
        w = np.array([1,2,3])
        ids = np.array([1,0,1])
        mean,ds,active = check.resample(x,w,ids,2,np.random.default_rng(61),257)
        self.assertEqual(active,2)
        np.testing.assert_allclose(mean,np.average(x,axis=0,weights=w))
        draws = np.random.default_rng(61).integers(2,size=(257,2))
        for y,row in zip(draws,ds,strict=True):
            u = np.array([sum(y==j) for j in ids]) * w
            np.testing.assert_allclose(row+mean,np.average(x,axis=0,weights=u))
        crit,rows = check.bands(mean,ds,198)
        scale = np.std(ds,axis=0,ddof=1)
        self.assertEqual(crit,sorted(np.max(abs(ds)/scale,axis=1))[197])
        np.testing.assert_allclose([r['high'] for r in rows],mean+crit*scale)

    def test_degeneracies(self):
        with self.assertRaises(ValueError):
            check.bands([1,0],np.zeros((50,2)),48)
        with self.assertRaisesRegex(ValueError,'zero mass'):
            check.resample([[1,0]],[1],[0],3,np.random.default_rng(5),500)
        with self.assertRaises(ValueError):
            check.resample([[1,0]],[0],[0],1,np.random.default_rng(5),10)
