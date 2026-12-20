"""Finite-draw and exchange regressions for the nominal-prefix comparison."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
from analysis.prefix_balance import limits,paired_masks,precision,TERMS,terms
from prefix_pairing import compare


def family(data,draws,seed):
    groups=np.asarray(data,dtype=np.int64)
    ranges=[[int(k),int(k)] for k in groups.sum(axis=0)]
    return precision([("test",groups,len(groups),ranges)],draws,draws,seed)


class Calibration(unittest.TestCase):
    def test_all_constants(self):
        z=family([[0]*7,[0]*7],19,9)
        self.assertIsNone(z["critical"])
        self.assertEqual([t["name"] for t in z["rows"]],list(TERMS))
        for t in z["rows"]:
            self.assertTrue(all(t[v] is None for v in ("se","low","high")))

    def test_constant_draws_with_unequal_pairs(self):
        data=[terms(row) for row in [(0,1,0,0,0,0),(0,1,0,0,1,0)]]
        z=family(data,2,4)
        self.assertIsNone(z["critical"])
        self.assertIsNone(z["rows"][0]["se"])
        self.assertEqual(z["rows"][0]["point"],50)
        h=family(data,17,4)
        self.assertGreater(h["critical"],0)
        self.assertGreater(h["rows"][0]["se"],0)
        self.assertIsNone(h["rows"][1]["high"])

    def test_joint_extrema(self):
        table=list(product(range(2),repeat=6))
        for pattern in product((-1,0,1),repeat=6):
            ok=[t for t in table if all(y==-1 or x==y for x,y in zip(t,pattern))]
            expected=[]
            for b,o,m,c,u,v in ok:
                g=int(b==0 and o==1)
                expected.append([g*(u-m),g*(c-v),g*(m-v),g*(u-c),
                                 g*((u-c)-(m-v)),m-v,u-c])
            self.assertEqual(limits(pattern),[(min(x),max(x)) for x in zip(*expected)])

    def test_countervailing_changes(self):
        def read(root,name,t,swapped):
            rows=[("g",uid,8,0,int(uid=="a")^int(swapped),int(t=="P"),1)
                  for uid in ("a","b")]
            return rows
        self.assertEqual(*[compare(*(read(None,"test",t,swap) for t in "PQ"))
                           for swap in (False,True)])
        with patch("analysis.prefix_balance.export",side_effect=read):
            with self.assertRaisesRegex(ValueError,"selected reading"):
                paired_masks(None,"test","PQ")


if __name__=="__main__":
    unittest.main()
