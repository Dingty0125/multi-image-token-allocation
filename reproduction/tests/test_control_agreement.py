"""All 64 grade patterns, common thresholds, paired tables, files and failures."""
import csv
from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import control_agreement as m

ROOT=Path(__file__).resolve().parents[1]


def tables(rows):
    first,second=[],[]
    for j,(k,s,v,w) in enumerate(rows):
        first.append(("g",str(j),8,0,v,k,1))
        second.append(("g",str(j),8,0,s,w,1))
    return first,second


class Cases(unittest.TestCase):
    def test_quarters(self):
        for row in product(range(5),repeat=6):
            out=m.clipped(*(F(x,4) for x in row))
            b,o,v,k,s,w=row
            expected={key:[0]*6 for key in ("agree","differ")}
            for z in range(b+1,o+1):
                p=int(v>=z)-int(k>=z)
                q=int(s>=z)-int(w>=z)
                target=expected["agree" if (k>=z)==(s>=z) else "differ"]
                for i,value in enumerate((1,p,q,q-p,p<0<q,p>0>q)):
                    target[i]+=value
            for name in out:
                self.assertEqual([4*x for x in out[name]],expected[name])

    def test_not_pointwise(self):
        a=m.compare(*tables([(".5",1,0,".5")]))["points"]
        self.assertEqual((a["all"]["P"],a["all"]["Q"]),(-50,50))
        self.assertEqual((a["all"]["forward"],a["agree"]["shift"]),(0,50))
        b=m.compare(*tables([(1,0,0,0),(0,1,0,0)]))["counts"]
        self.assertEqual((b["all"]["P"],b["all"]["Q"]),(-1,1))
        self.assertEqual(b["agree"]["mass"],0)

    def test_pair_witness(self):
        reports=[]
        margins=[]
        for change in (0,1):
            rows=[(k,s,k^s^change,k^s^change) for k,s in product(range(2),repeat=2)]
            rows.append((1,1,0,0))
            totals=[]
            for i,j in combinations(range(4),2):
                totals.append(sorted((r[i],r[j]) for r in rows))
            margins.append(totals)
            d=m.compare(*tables(rows))["counts"]
            self.assertEqual([d["all"][k] for k in ("P","Q")],[-1,1])
            reports.append(d)
        self.assertEqual(*margins)
        self.assertEqual(reports[0]["pair_bounds"],reports[1]["pair_bounds"])
        self.assertEqual([r["differ"]["Q"] for r in reports],[-1,1])
        self.assertEqual([r["agree"]["shift"] for r in reports],[4,0])
        self.assertEqual([r["differ"]["shift"] for r in reports],[-2,2])

    def test_cli_and_invalid(self):
        first,second=tables([(1,0,0,0),(1,1,0,0)])
        first.append(("other","3",8,1,1,1,0))
        second.append(("other","3",8,1,1,1,0))
        actual=m.compare(first,second[::-1])
        self.assertFalse(actual["equal_size"])
        self.assertNotIn("counts",actual)
        self.assertEqual(actual["points"]["all"]["mass"],50)
        self.assertEqual(actual["points"]["agree"]["shift"],50)
        self.assertEqual(actual["points"]["differ"]["shift"],25)
        for col,val in enumerate(("g2","missing",9,1,1.1,-1,0)):
            changed=list(second[0])
            changed[col]=val
            with self.assertRaises(ValueError):m.compare(first,[changed]+second[1:])
        with self.assertRaises(ValueError):m.compare(first,second+second[:1])
        with self.assertRaises(ValueError):m.compare([],[])
        with self.assertRaises(ValueError):m.clipped(0,1,2,0,0,0)
        with TemporaryDirectory() as tmp:
            paths=[]
            for name,values in zip(["P","Q"],(first,second),strict=True):
                file=Path(tmp)/(name+".csv")
                paths.append(str(file))
                with file.open("w",newline="") as stream:
                    writer=csv.writer(stream)
                    writer.writerow(["group","request","width","B","M","C","O"])
                    writer.writerows(values)
            cmd=[sys.executable,"-BS",str(ROOT/"control_agreement.py"),*paths,"--exact"]
            data=json.loads(subprocess.check_output(cmd,cwd=tmp))
            self.assertEqual(F(data["points"]["agree"]["mass"]),25)
            self.assertEqual(F(data["points"]["differ"]["P"]),-25)
            with file.open("a") as stream:stream.write("g,1,8,0,0,0,1\n")
            reply=subprocess.run(cmd,cwd=tmp,capture_output=True,text=True)
            self.assertNotEqual(reply.returncode,0)
            self.assertIn("duplicate",reply.stderr)


if __name__=="__main__":
    unittest.main()
