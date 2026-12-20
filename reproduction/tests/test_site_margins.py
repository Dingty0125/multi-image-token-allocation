"""Verify the implications of pairwise margins under binary regrading."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase

from analysis.site_margins import majority


class PairwiseTest(TestCase):
    def test_record_inequality(self):
        for o,z,h in product((F(i,6) for i in range(7)),repeat=3):
            g=max(0,h-o)
            r=max(0,min(h,z)-o)
            self.assertLessEqual(g-r,max(0,h-z))
            self.assertEqual(g-r,max(0,h-max(o,z)))

    def test_all_regrades(self):
        for row in product(range(2),repeat=3):
            o,z,h=row
            for f in product(range(2),repeat=3):
                result=majority([(1,1,int(h>o))],int(h>z),f)
                for a,b,c in product(*[(0,1) if j else (t,) for t,j in zip(row,f)]):
                    self.assertGreaterEqual((2*b-1)*c*(1-a),result["flag_lower"])
                self.assertLessEqual(result["recovered_lower"],h*z*(1-o))

    def test_certificates_are_only_sufficient(self):
        s=majority([(200,2,150)],10,[1,2,3])
        self.assertTrue(s["empirical_majority"] and s["flag_majority"])
        self.assertLess(F(s["tail_upper"]),F(1,180))
        t=majority([(5,2,5)],2,[0,1,0])
        self.assertFalse(t["empirical_majority"] or t["flag_majority"])
        self.assertGreater(t["credit_lower"],0)
        r=majority([(5,1,0)],0,[0,0,0])
        self.assertEqual(r["tail_upper"],"1")
        self.assertFalse(r["empirical_majority"])
        with self.assertRaises(AssertionError):majority([(10,2,21)],1,[0,0,0])
