import unittest
from analysis.common_pairing import mix,zero


class TestAffine(unittest.TestCase):
    def test_mix(self):
        def row(v):
            return dict(est=v,sim_lo=v-.02,sim_hi=v+.03,adverse=v-.01,
                        favorable=v+.05,adverse_any=v-.025,favorable_any=v+.07)
        h,m=row(.06),row(-.24)
        self.assertEqual(mix(h,m,0),m)
        self.assertEqual(mix(h,m,1),h)
        self.assertAlmostEqual(mix(h,m,.7)['est'],-.03)
        self.assertAlmostEqual(mix(h,m,.7)['sim_hi'],0)
        for p in (-.1,1.2,float('nan')):
            with self.assertRaises(AssertionError):mix(h,m,p)

    def test_roots(self):
        self.assertEqual(zero(0,0),'all')
        self.assertAlmostEqual(zero(.06,-.24),.8)
        self.assertAlmostEqual(zero(-.06,.24),.8)
        self.assertEqual(zero(.2,0),0)
        self.assertEqual(zero(0,-.2),1)
        self.assertIsNone(zero(.3,.3))
        self.assertIsNone(zero(-.4,-.3))

