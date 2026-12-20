import itertools
import unittest
try:
    import numpy as np
    from analysis.priced_precision import exact_sd, maxima
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    np=None


@unittest.skipIf(np is None,'Requires numpy')
class TestPrecision(unittest.TestCase):
    def test_exhaustive_sd(self):
        x=np.array([(0.,1.,1.),(-1.,2.,1.),(.5,3.,1.)])
        resampled=np.array([x[list(ix)].mean(axis=0) for ix in itertools.product(range(3),repeat=3)])
        np.testing.assert_allclose(exact_sd(x),resampled.std(0),atol=1.e-15)

    def test_batches_and_shared_groups(self):
        x=np.arange(8.).reshape(4,2)
        y=np.column_stack((x,x[:,0]*3,np.ones(4)))
        a=maxima([x],31,110,chunk=5)
        b=maxima([y],31,110,chunk=43)
        np.testing.assert_allclose(a,b,atol=1.e-15)
        z=maxima([np.ones((3,2))],21,200)
        self.assertTrue((z==0).all())


if __name__=='__main__':
    unittest.main()
