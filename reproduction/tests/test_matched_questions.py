"""Tiny paired effects with the same eligible questions."""
from unittest import TestCase,skipIf
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import matched_questions as x


@skipIf(np is None,'Requires NumPy')
class Matched(TestCase):
    def test_borrow(self):
        np.testing.assert_array_equal(x.exchange([1,0]),[0.,1.])
        np.testing.assert_array_equal(x.exchange([0,0,1]),[.5,.5,0.])
        with self.assertRaises(AssertionError):x.exchange([0])

    def test_opposing(self):
        cells=x.q.values(np.zeros((2,3,17)))
        cells[0,:,5]=1
        cells[1,:,6]=1
        cells[1,:,3]=1
        cells[0,:,4]=1
        h=np.array([[1,0],[0,1]])
        z,v=x.effects(cells,h)
        np.testing.assert_array_equal(v['3.one.small'],[1.,0.,.5])
        np.testing.assert_array_equal(z['7.ordinary_delta.small.current_other'],[2.,2.,2.])
        np.testing.assert_array_equal(z['s.ordinary_delta.large.current_other'],[-2.,-2.,-2.])

    def test_coefficient_cancel(self):
        cells=np.zeros((3,3,17,3))
        cells[:,:,:,:]=[.2,0.,1.]
        h=np.array([[1,1],[1,1],[1,1]])
        z,v=x.effects(cells,h)
        np.testing.assert_array_equal(z['3.one.small.current_other'],0)
        np.testing.assert_array_equal(z['s.E.large.other_coin'],[0.,-.5,.5])
