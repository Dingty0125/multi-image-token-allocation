import unittest

try:
    import numpy as np
    from analysis.strength_precision import check
except ModuleNotFoundError as err:
    if err.name!='numpy':
        raise
    np = None


@unittest.skipIf(np is None,'Requires NumPy')
class Precision(unittest.TestCase):
    def test_direct_resampling(self):
        s = np.random.default_rng(7).integers(-8,9,size=(186,4))/8
        s[:,0] = 0
        params = list('ABCD'),s,261226
        checked = check(*params,draws=2047,chunk=997)
        averages = s.mean(0)
        sd = s.std(axis=0)/np.sqrt(186)
        indexes = np.random.default_rng(params[2]).integers(186,size=(2047,186))
        errors = s[indexes].mean(1)-averages
        direct = np.quantile(np.abs(errors[:,1:]/sd[1:]).max(1),.95)
        self.assertAlmostEqual(checked['critical'],direct,places=12)
        for i,name in enumerate(params[0]):
            row = checked['scores'][name]
            self.assertAlmostEqual(row['se'],sd[i],places=13)
            if i:
                self.assertAlmostEqual(row['sim_hi'],averages[i]+direct*sd[i],places=12)
            else:
                self.assertNotIn('sim_lo',row)

    def test_no_variation(self):
        obj = check(['x'],np.ones((186,1)),7,draws=109)
        self.assertIsNone(obj['critical'])
        self.assertEqual(obj['changes'],[])

