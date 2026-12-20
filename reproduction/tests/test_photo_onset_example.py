"""The seven-column interface and the matrix analysis should agree exactly on counts."""
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

from analysis import photo_match as full
import onset_example as mini

ROOT=Path(__file__).resolve().parents[1]


class MatchedPanels(unittest.TestCase):
    def test_grades(self):
        for key,(name,n,m) in full.PANEL.items():
            base,_=full.panel(full.DATA,key)
            for exchange in (False,True):
                original=base["exchange"]["repeat"] if exchange else base["primary"]
                p,q=mini.photos(name,exchange)
                out=mini.compare(p,reversed(q))
                self.assertEqual(out["counts"],original["matrix"])
                self.assertEqual((out["groups"],out["requests"],out["width"]),(n,n*m,288))
                for field,term in (("H_first","P"),("H_second","Q"),("change","delta")):
                    self.assertAlmostEqual(100*out[field],original["points"][term],places=12)
                for field,term in (("changed","movement"),("direct_contribution","direct"),
                                   ("other_contribution","residual")):
                    self.assertAlmostEqual(n*m*out[field],original[term],places=11)

    def test_files(self):
        for name in ("single","familiar"):
            args=[sys.executable,"-BS","onset_example.py","--photos",name]
            if name=="single":args.append("--exchange")
            grids=[]
            for tag in ("P","Q"):
                text=subprocess.check_output(args+["--export",tag],cwd=ROOT,text=True)
                grids.append(list(mini.read_csv(io.StringIO(text))))
            self.assertEqual(mini.compare(*grids),json.loads(subprocess.check_output(args,cwd=ROOT)))
        with self.assertRaises(ValueError):mini.compare(mini.photos("familiar")[0],mini.example()[1])
        with self.assertRaises(ValueError):mini.compare(mini.photos("single")[0],mini.photos("single",True)[1])

    def test_cli(self):
        for values in (["--exchange"],["--photos","single","--exact"],
                       ["--pages","7B","--photos","single"],["--photos","single","p.csv","q.csv"]):
            run=subprocess.run([sys.executable,"-BS","onset_example.py",*values],cwd=ROOT,capture_output=True)
            self.assertEqual(run.returncode,2)


if __name__=="__main__":unittest.main()
