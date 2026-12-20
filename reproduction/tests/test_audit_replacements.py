"""Finite examples for the CSV interface and independent point reconstruction."""
import io
from itertools import product
from fractions import Fraction as F
import unittest
from pathlib import Path
import subprocess
import sys

import audit_replacements as audit


class ReplacementAudit(unittest.TestCase):
    def test_thresholds(self):
        for b,o,a in product(range(5),repeat=3):
            kept = other = lost = 0
            for t in range(1,5):
                kept += b<t<=o and t<=a
                other += b<t and o<t and t<=a
                lost += a<t<=b
            got = audit.classify(*(F(v,4) for v in (b,o,a)))
            self.assertEqual(got,tuple(F(v,4) for v in (a,kept,other,lost)))

    def test_mixed_sizes(self):
        stream = "group,request,B,O,test\nA,1,0,1/2,1\nB,2,1,1,.25\nB,3,0,0,0\n"
        names,items = audit.custom(io.StringIO(stream))
        groups = audit.summarize(names,items,"groups")["policies"]["test"]
        pooled = audit.summarize(names,items,"rows")["policies"]["test"]
        self.assertEqual(groups,dict(score=F(225,4),kept=25,other=25,lost=F(75,4)))
        self.assertEqual(pooled,dict(score=F(125,3),kept=F(50,3),other=F(50,3),lost=25))

    def test_reject(self):
        header = "group,request,B,O,p\n"
        for body in ["", "g,1,0,1,\n", "g,1,1,0,1\ng,1,0,0,0", " g,1,1,1,1",
                     "g,,0,1,0","g,1,0,1,1.01","g,1,nan,0,1","g,1,0,1,-1/20","g,1,0,1,1/0",
                     "g,1,0,1,1,0"]:
            with self.subTest(body=body), self.assertRaises(ValueError):
                audit.custom(io.StringIO(header+body))
        for head in ("group,request,B,O,p,p","group,request,O,B,p,q",
                     "group,request,B,O,p,group","group,request,B,O,p,"):
            with self.assertRaises(ValueError):
                audit.custom(io.StringIO(head+"\ng,1,0,1,0,1\n"))

    def test_no_external_packages(self):
        for panel,correct,gains in (("matched",2475,357),("aligned",1934,271)):
            out = subprocess.check_output([sys.executable,"-BS",str(Path(audit.__file__)),
                                           "--photos",panel,"--export"],text=True)
            names,items = audit.custom(io.StringIO(out))
            data = audit.summarize(names,items,"rows")["policies"]["X"]
            self.assertEqual([data[k]*len(items)/100 for k in ("score","kept")],[correct,gains])

    def test_manual_orient(self):
        # Both layouts for duplicate anchors and the empty side.
        for i,policy in enumerate(audit.NAMES):
            label = {"B":(4,4),"O":(8,0),"001":(14,12),"Keep":(7,1),
                     "101":(15,11),"X":(6,2),"Z":(5,3),"Hard":(16,10)}
            self.assertEqual(tuple(row[i] for row in audit.PLAN),label[policy])


if __name__=="__main__":
    unittest.main()
