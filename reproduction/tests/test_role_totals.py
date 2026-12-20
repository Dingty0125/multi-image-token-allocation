"""Cross-check the partition and sensitivity bounds with synthetic calls."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from analysis import role_totals as a
from analysis import prefix_roles as locked
from test_prefix_roles import fake


class Totals(unittest.TestCase):
    def test_partition(self):
        for bits in product((0,1),repeat=10):
            z=a.values(bits)
            self.assertEqual(len(z),24)
            self.assertEqual(z[8:16],locked.terms(bits)[1:])
            self.assertEqual(z[:8],locked.terms((0,1)+bits[2:])[1:])
            self.assertEqual(z[:8],tuple(x+y for x,y in zip(z[8:16],z[16:],strict=True)))
            self.assertEqual(a.limits(bits),(z,z))

    def test_shared_membership(self):
        # B may move two M-only readings together. Their difference must stay zero.
        lo,hi=a.limits((-1,1,1,0,1,0,0,1,0,1))
        for col in (0,8,16):
            self.assertEqual((lo[col+7],hi[col+7]),(0,0))
            self.assertEqual((lo[col+4],hi[col+4]),(-2,-2 if not col else 0))
            self.assertEqual((lo[col],hi[col]),(1 if not col else 0,1))
        # At least one column changes. Its endpoints cannot be added to another column's.
        self.assertNotEqual(lo[0],lo[8]+lo[16])
        self.assertNotEqual(hi[0],hi[8]+hi[16])

    def test_all_free(self):
        v=((1,)*4+(2,)*4)*3
        self.assertEqual(a.limits((-1,)*10),(tuple(-x for x in v),v))

    def test_layout(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake(root,"visual")
            for x in a.analyze(root)["panels"].values():
                self.assertEqual(x["primary"],x["exchange"])
                self.assertFalse(x["primary"]["observed"])
                self.assertFalse(x["primary"]["adverse"])
                t=x["primary"]["terms"]
                for col in a.COLUMNS:
                    self.assertEqual(t["V-P"][col]["count"],0)
                    self.assertEqual(t["Q-D"][col]["count"],0)
                    self.assertEqual(t["Q-V"][col],t["D-P"][col])
                    self.assertEqual(t["P"][col],t["V"][col])


if __name__=="__main__":
    unittest.main()
