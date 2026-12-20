"""Check the conservative comparison rule, including an uninformative or zero-width input."""
from unittest import TestCase,skipIf
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis.retained_gain import implication


def row(x,y,z):
    return dict(est=x,sim_lo=y,sim_hi=z,adverse=-1.,favorable=1.)


@skipIf(np is None,'Requires NumPy')
class Implication(TestCase):
    def test_joint(self):
        a,b,c,d=row(.3,.1,.5),row(.2,.16,.29),row(.1,-.05,.13),row(.1,-.07,.21)
        r=implication(a,b,c,d)
        self.assertTrue(r['supported'])
        self.assertFalse(r['wider_guard'])
        self.assertAlmostEqual(r['margin'],.1)
        self.assertAlmostEqual(r['lower'],.03)
        self.assertAlmostEqual(r['upper'],.34)
        self.assertAlmostEqual(r['guard'],-.05)
        self.assertFalse(r['flag_survives'])

    def test_sign(self):
        a,b,c=row(.3,.0,.5),row(.2,.16,.29),row(.1,-.05,.14)
        self.assertFalse(implication(a,b,c,c)['supported'])
        a['sim_lo']=.01
        c['sim_hi']=.16
        self.assertFalse(implication(a,b,c,c)['supported'])
        b.pop('sim_lo')
        self.assertFalse(implication(a,b,c,c)['supported'])
        a['est']=.4
        with self.assertRaises(ValueError):implication(a,b,c,c)
