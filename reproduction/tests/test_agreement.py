"""Observed totals, per-layout marks and direct extrema."""
from itertools import product
import unittest
from analysis import agreement as a


class SourceTests(unittest.TestCase):
    def test_all_completions(self):
        for states in product(range(3),repeat=6):
            joint=[]
            for row in product(range(2),repeat=6):
                if any(i!=2 and i!=j for i,j in zip(states,row)):continue
                b,o,v,k,s,w=row
                if b or not o:
                    joint.append((0,)*6)
                elif k==s:
                    joint.append((2*k-v-w,0,2*k-v-w,2*k-v-w,0,0))
                else:
                    joint.append((0,1-v-w,1-v-w,v+w-1,v-k,s-w))
            expected=tuple((min(x),max(x)) for x in zip(*joint))
            self.assertEqual(a.envelope(states),expected)
        with self.assertRaises(ValueError):a.envelope((0,0,0,0,0,3))

    def test_panels(self):
        report=a.analyze()
        expected={"familiar":(1088,-59,40,[78,123]),"single":(628,-45,23,[58,83]),
                  "two":(1808,-84,74,[128,180]),"U":(696,-28,23,[34,66]),
                  "N":(696,-29,23,[35,69]),"A":(696,-26,11,[27,43]),"X":(696,-28,26,[44,65])}
        self.assertEqual(set(expected),set(report["photos"]))
        for name,z in report["photos"].items():
            n,p,q,limits=expected[name]
            self.assertEqual(z["requests"],n)
            self.assertTrue(z["same_marks"] and z["same_endpoints"] and z["robust"])
            d=z["counts"]
            self.assertEqual([d["all"][k] for k in ("P","Q","shift")],[p,q,q-p])
            self.assertTrue(2*d["pair_bounds"]["shift_agree"][0]>q-p)
            self.assertTrue(2*d["marginal_bounds"]["shift_agree"][0]<=q-p)
            self.assertEqual(2*d["bounds"]["shift_agree"][0]>q-p,name in ("familiar","single","two"))
            for layout in a.LAYOUTS:self.assertEqual(z["flags"][layout]["bounds"]["total"],limits)
        for name,points in zip(("7B_anls","7B_exact","Smol_anls","Smol_exact"),(.20,.22,.89,0),strict=True):
            self.assertEqual(round(report["pages"][name]["points"]["all"]["shift"],2),points)


if __name__=="__main__":
    unittest.main()
