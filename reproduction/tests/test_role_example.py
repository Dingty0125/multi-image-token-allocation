"""Compare the portable example against synthetic complete exchanges."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import role_example
from test_prefix_roles import fake
from analysis.prefix_roles import panel,GRIDS


class Portable(unittest.TestCase):
    def test_example(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake(root,"other")
            result=role_example.compute(root)
            for name in GRIDS:
                full=panel(root,name)[0]
                self.assertEqual(result[name]["changed"],0)
                for tag in ("primary","exchange"):
                    x=full[tag]
                    y=result[name][tag]
                    self.assertEqual(y["joint"],x["joint"])
                    self.assertEqual(y["gain"],x["totals"]["gain"])
                    for mode,row in y["modes"].items():
                        self.assertEqual(row[:3],[x["recovered"]["M"+mode],x["recovered"]["C"+mode],
                                                  x["totals"][mode]])

    def test_exchange(self):
        raw=[0]*22
        raw[18]=raw[21]=1
        raw[4]=1
        raw[7]=1
        a=role_example.selected(raw,0)
        b=role_example.selected(raw,1)
        self.assertEqual(a[4:6],[1,0])
        self.assertEqual(b[4:6],[0,1])
        self.assertEqual(role_example.count([a,b])["modes"]["V"],[1,0,1,50.])
        raw[19]=1
        with self.assertRaises(AssertionError):role_example.selected(raw,1)


if __name__=="__main__":unittest.main()
