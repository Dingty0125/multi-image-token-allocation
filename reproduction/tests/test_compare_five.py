"""Use only the five grades and exact threshold identities for the public-facing readout."""
from fractions import Fraction as F
from io import StringIO
from itertools import product
import unittest

import compare_five as c


class Reader(unittest.TestCase):
    def test_reference(self):
        x=c.compare(c.photos(),"rows",True)
        self.assertEqual((x["records"],x["groups"]),(4220,693))
        self.assertEqual(list(x["all"].values()),[2596,3078,2856,3200,2937])
        self.assertEqual(list(x["kept"].values()),[0,361,409,477,522])
        self.assertEqual(x["kept_contrasts"]["001-100"],-48)
        self.assertEqual(x["all_contrasts"]["101-100"],344)
        p=x["fixed_001_minus_100"]
        self.assertEqual([p[k]["gain"] for k in ("shared","leave","enter")],[477,45,289])
        self.assertEqual([p[k]["net"] for k in ("shared","leave","enter")],[-36,-12,172])
        self.assertEqual(p["101"],dict(gain=766,net=136))

    def test_thresholds(self):
        for row in product((F(0),F(1,2),F(1)),repeat=5):
            x=c.compare([("one","one",row)],"rows",True)
            by=x["fixed_001_minus_100"]
            seen={k:[0,0] for k in by}
            for t in (F(1,2),F(1)):
                b,m,s,r,o=map(lambda v:int(v>=t),row)
                if b:continue
                if o:seen["111"][0]+=1;seen["111"][1]+=m-s
                if r:seen["101"][0]+=1;seen["101"][1]+=m-s
                if o or r:
                    k="shared" if o and r else "leave" if o else "enter"
                    seen[k][0]+=1
                    seen[k][1]+=m-s
            for k,(a,b) in seen.items():
                self.assertEqual(by[k],dict(gain=F(a,2),net=F(b,2)))

    def test_csv(self):
        header=",".join(c.HEADER)+"\n"
        row="g,1,0,1/2,0,.8,1\n"
        source=header+row+"other,1,0,0,0,0,0\nother,2,0,0,0,0,0\n"
        x=c.compare(c.own(StringIO(source)),"groups",True)
        self.assertEqual(x["all"]["101"],40)
        self.assertEqual(x["kept"]["001"],25)
        self.assertEqual(x["fixed_001_minus_100"]["101"]["gain"],40)
        for csvtext in [header,header+row+row,header+row.replace(".8","2.1"),
                        "wrong\n"+row,header+row.replace("g,"," ,")]:
            with self.assertRaises(ValueError):c.compare(c.own(StringIO(csvtext)),"rows",True)
