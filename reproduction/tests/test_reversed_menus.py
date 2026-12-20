"""Exercise every required or unused grade of a 25-action direction test."""
from itertools import product
import unittest
import numpy as np
from analysis import reversed_menus as s


class Menus(unittest.TestCase):
    def test_coordinates(self):
        cols = s.strength.columns()
        for p,low,way,menu in product((0,1),("f1","n1"),s.WAYS,s.LEVELS):
            passed,failed = s.indices(cols,p,low,way,menu)
            self.assertEqual(len(passed),4)
            self.assertTrue(set(passed).isdisjoint(failed))
            for i,tag in enumerate((low,"n4")):
                prefix,other = ("C","M") if (way=="forward")== (i==0) else ("M","C")
                self.assertIn(cols.index(tag+"."+prefix+"14."+str(p)),passed)
                self.assertIn(cols.index(tag+".O14."+str(p)),passed)
                self.assertIn(cols.index(tag+".B"),failed)
                for w in (10,12,14,15):
                    self.assertEqual(cols.index(f"{tag}.{other}{w}.{p}") in failed,
                                     menu=="full" or w==14)
                    self.assertNotIn(cols.index(f"{tag}.{prefix}{w}.{p}"),failed)
                    for arm in "MCO":
                        self.assertEqual(cols.index(f"{tag}.{arm}{w}.{1-p}") in failed,
                                         menu in ("opposed","full") or (w==14 and menu=="seven"))

    def test_each_call_is_free_or_required(self):
        cols = s.strength.columns()
        for p,low,way,menu in product((0,1),("f1","n1"),s.WAYS,s.LEVELS):
            yes,no = s.indices(cols,p,low,way,menu)
            ok = np.zeros((75,75),bool)
            ok[:,yes] = True
            mask = np.eye(75,dtype=bool)
            slots = np.full(75,p)
            target = np.ones(75,bool)
            target[yes+no] = False
            clean = s.event(ok,mask,slots,cols,low,way,menu)
            np.testing.assert_equal(clean["forced"],target)
            self.assertTrue(clean["observed"].all())
            changed = s.event(ok^mask,mask,slots,cols,low,way,menu)
            np.testing.assert_equal(changed["observed"],target)
            self.assertTrue(changed["possible"].all())
            fixed = s.event(ok^mask,~mask,slots,cols,low,way,menu)
            np.testing.assert_equal(fixed["possible"],target)

    def test_winner_is_not_substitutable(self):
        cols = s.strength.columns()
        x = np.zeros((2,75),bool)
        for k in ["f1.C15.1","f1.O14.1","n4.M14.1","n4.O14.1"]:
            x[:,cols.index(k)]=True
        x[0,cols.index("f1.C14.1")]=True
        x[1,cols.index("f1.C12.1")]=True
        np.testing.assert_equal(s.event(x, x&False, np.ones(2,int), cols, "f1",
                                        "forward", "full")["observed"],[True,False])

