"""One final period, reserved strings, unmodified source grades and paired eligibility."""
import gzip,json
import unittest
from analysis import page_period as study
from rerun import page_period as raw


class FinalPeriod(unittest.TestCase):
    def test_single(self):
        for s,t in (("Word .  ","word"),("3.14","3.14"),("A..","a."),("A . .","a ."),
                    (" A . B ","a . b"),("X?","x?"),("Ab。","ab。"),(".", "")):
            self.assertEqual(raw.trim(s),t)
        self.assertEqual(raw.response("XYZ.",["XYZ"]),(0.75,0,1,1,1.,1))
        self.assertEqual(raw.response("xyz",["xyz."]),(0.75,0,0,0,1.,1))
        self.assertEqual(raw.response("xyz..",["xyz."])[2:],(1,1,0.75,0))
        self.assertEqual(raw.response("X.",["X"]),(0.5,0,1,1,1.,1))
        self.assertEqual(raw.response("X.",["Y","x ."])[-2:],(1.,1))
        self.assertEqual(raw.response("nOnE .",["none"])[3:],(0,0.,0))
        self.assertEqual(raw.response(".",["."])[2:],(1,0,0.,0))

    def test_all_rows(self):
        result=study.analyze()
        ref=json.loads(gzip.decompress((study.base.DATA/"page_period.json.gz").read_bytes()))
        for key,counts in (("poeval7",(258,10,1,199,200)),("poevals",(260,259,139,5,144))):
            k=result[key]
            z=k["gains"]
            self.assertEqual((z["n"],z["terminal"],z["rescued"],k["original"]["exact"]["positive"],
                              k["normalized"]["exact"]["positive"]),counts)
            self.assertEqual(len(ref[key]),834)
            for column in ("score","exact"):
                rows=ref[key]
                groups={}
                for x in rows:
                    s=1 if x["slot"]==0 else -1
                    q=x[column]
                    b,o=q[4],q[4+4*s]
                    f=lambda y:max(0.,min(y,o)-b)
                    row=[max(0.,o-b)]+[f(q[j+s])-f(q[j+3*s]) for j in (4,13)]
                    groups.setdefault(x["group"],[]).append(row)
                self.assertEqual(len(groups),173)
                for i,t in enumerate(("gain","P","Q")):
                    value=100*sum(sum(x[i] for x in v)/len(v) for v in groups.values())/len(groups)
                    self.assertAlmostEqual(value,k["normalized"][column][t],places=10)


if __name__=="__main__":
    unittest.main()
