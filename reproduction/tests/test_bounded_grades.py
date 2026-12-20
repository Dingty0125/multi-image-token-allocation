import unittest
from itertools import product
try:
    import numpy as np
    from analysis.bounded_grades import contributions,outer
except ModuleNotFoundError as err:
    if err.name!='numpy':
        raise
    np = None


@unittest.skipIf(np is None,'Requires NumPy')
class Bounds(unittest.TestCase):
    def test_all_three_columns(self):
        coeff = np.asarray([[1,-1,0],[0,1,0],[-2,1,1]])
        for flag in product([0,1],repeat=3):
            for x in product([0,1],repeat=3):
                possibilities = list(product(*[range(2) if f else [a] for a,f in zip(x,flag)]))
                effects = np.array(possibilities) @ coeff
                z = contributions(np.array([x]),np.array([flag]),coeff)
                np.testing.assert_array_equal(z[0,:,0],effects.min(0))
                np.testing.assert_array_equal(z[0,:,1],effects.max(0))

    def test_unknown_or_unstable(self):
        def row(x):
            return {'a.lo':dict(est=-.3,sim_lo=-.4),'a.hi':dict(est=-.1,sim_hi=x)}
        self.assertFalse(outer(row(-.01),row(.001))['a']['negative'])
        self.assertTrue(outer(row(-.01),row(-.009))['a']['negative'])
        no = row(-.01)
        del no['a.hi']['sim_hi']
        self.assertFalse(outer(row(-.01),no)['a']['negative'])
        self.assertFalse(outer(row(-.01),row(0.))['a']['negative'])

