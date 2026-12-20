"""Compare the standard-library two-file path to the full document statistics."""
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

from analysis.page_onset import analyze
import onset_example as example

ROOT=Path(__file__).resolve().parents[1]


class CheckDocumentExample(unittest.TestCase):
    def test_decimal_integration(self):
        result=analyze()
        for reader,k in (("7B","poeval7"),("Smol","poevals")):
            for exact,key in ((False,"score"),(True,"exact")):
                expected=result["panels"][k][key]
                p,q=example.pages(reader,exact)
                self.assertEqual(len(p),834)
                out=example.compare(p,reversed(q))
                self.assertEqual((out["groups"],out["width"]),(173,384))
                for target,origin in [("gain","gain"),("H_first","P"),("H_second","Q"),
                                      ("change","delta"),("changed","movement"),
                                      ("direct_contribution","direct"),("other_contribution","residual")]:
                    self.assertAlmostEqual(100*out[target],expected["points"][origin],places=10)
                for i in range(4):
                    for j in range(4):
                        self.assertAlmostEqual(100*out["weighted"][i][j],
                                               expected["points"]["matrix"][i][j],places=10)
                if exact:self.assertEqual(out["counts"],expected["raw"]["matrix"])

    def test_csv(self):
        cmd=[sys.executable,"-BS","onset_example.py","--pages","Smol","--exact"]
        given=[]
        for tag in ("P","Q"):
            text=subprocess.check_output(cmd+["--export",tag],cwd=ROOT,text=True)
            given.append(list(example.read_csv(io.StringIO(text))))
            self.assertEqual(len(given[-1]),834)
        answer=json.loads(subprocess.check_output(cmd,cwd=ROOT))
        self.assertEqual(example.compare(*given),answer)
        self.assertEqual(answer,example.compare(*example.pages("Smol",True)))
        uid=given[0][0]
        uid=list(uid)
        uid[3]=1-float(uid[3])
        given[0][0]=uid
        with self.assertRaisesRegex(ValueError,"B or O changed"):
            example.compare(*given)

    def test_options(self):
        cmd=[sys.executable,"-BS","onset_example.py"]
        for bad in (["--exact"],["--pages","Smol","a","b"],["--pages","3B"]):
            proc=subprocess.run(cmd+bad,cwd=ROOT,capture_output=True)
            self.assertEqual(proc.returncode,2)


if __name__=="__main__":
    unittest.main()
