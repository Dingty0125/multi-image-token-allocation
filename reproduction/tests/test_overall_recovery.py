"""Exhaustive small examples and one check using the recorded grid."""
import unittest
from itertools import product
import numpy as np
from analysis import overall_recovery as s


def integrate(v):
    last=0.
    all_,gain,unused=0.,0.,0.
    for t in sorted(set(v)-{0}):
        b,m,c,o=[int(x>=t) for x in v]
        value=(t-last)*(m-c)
        all_+=value
        if o and not b:
            gain+=value
        else:
            unused+=value
        last=t
    return all_,gain,unused


class OverallRecovery(unittest.TestCase):
    def test_intervals(self):
        cases=np.asarray(list(product((0.,.25,.625,1.,-1.),repeat=4)))
        release=cases<0
        values=np.where(release,.25,cases)
        np.testing.assert_allclose(s.readings(values),np.asarray([integrate(v) for v in values]))
        a,b=[],[]
        for case in cases:
            possibilities=np.array([integrate(v) for v in product(*[
                (0.,.25,.5,.625,1.) if t<0 else (t,) for t in case])])
            a.append(possibilities.min(axis=0))
            b.append(possibilities.max(axis=0))
        np.testing.assert_array_equal(s.limits(values,release,False),np.asarray(a))
        np.testing.assert_array_equal(s.limits(values,release,True),np.asarray(b))

    def test_equal_groups(self):
        v=np.array([[1.,1.],[0.,0.],[0.,1.],[0.,0.]])
        y=s.grouped(v,np.array([0,1,1,1]),2).mean(0)
        np.testing.assert_allclose(y,[.5,2./3.])
        self.assertEqual(s.signs(1,0),"zero")
        self.assertEqual(s.signs(-1,1),"C_to_M")

    def test_grid(self):
        for base,n in zip(s.BASES,s.SIZES,strict=True):
            _,rows=s.block(base,n,"score")
            self.assertEqual(len(rows),14)
            for reader in "37":
                high=[k for k in rows if k.startswith(base+reader) and k.endswith("4")]
                self.assertEqual(high,[base+reader+".n4"])

    def test_release(self):
        r={name:dict(low=-1.,high=1.,flag_min=-1.,flag_max=1.,estimate=v)
           for name,v in (("all",.2),("gain",-.2))}
        self.assertEqual(s.classify(r),dict(direction="M_to_C",preserved=False,separated=False))
        r["all"].update(flag_min=.01,low=.05)
        r["gain"].update(flag_max=-.01,high=0.)
        self.assertTrue(s.classify(r)["preserved"])
        self.assertFalse(s.classify(r)["separated"])


if __name__=="__main__":
    unittest.main()
