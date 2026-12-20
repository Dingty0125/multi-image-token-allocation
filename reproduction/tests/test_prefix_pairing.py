"""Exchange the C readings and verify the marginal and linked calculations."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
import unittest

from prefix_pairing import compare,cross,exchange
from onset_example import photos,pages
from role_example import export

ROOT=Path(__file__).resolve().parents[1]


def one(m,c,b=0,o=1):
    return [("pair","item",288,b,m,c,o)]


class Exchange(unittest.TestCase):
    def test_all_binary_readings(self):
        for b,o,i,j in product(range(2),range(2),range(4),range(4)):
            m,c=divmod(i,2)
            u,v=divmod(j,2)
            z=compare(one(m,c,b,o),one(u,v,b,o))
            swapped=compare(one(m,v,b,o),one(u,c,b,o))
            self.assertEqual(z["crossed"],swapped["common"])
            self.assertEqual(z["common"],swapped["crossed"])
            self.assertEqual(z["group_lower"],100*int(o>b and i!=j))
            self.assertEqual(z["common"]["movement"],z["group_lower"])
            self.assertEqual(cross(i,j),(2*m+v,2*u+c))
            self.assertEqual(cross(*cross(i,j)),(i,j))
            self.assertEqual(z["a"],100*(u-m)*(o>b))
            self.assertEqual(z["b"],100*(c-v)*(o>b))

    def test_all_cells(self):
        m=[list(range(i,i+4)) for i in range(0,16,4)]
        self.assertEqual(exchange(exchange(m)),m)
        self.assertEqual(exchange(m)[0][3],m[1][2])
        self.assertEqual(exchange(m)[3][0],m[2][1])
        with self.assertRaises(ValueError):exchange([[1,2],[3,4]])

    def test_thresholds_precede_magnitudes(self):
        # The two changed intervals do not overlap. Taking magnitudes after
        # integration gives only the lower bound of 30, instead of 50.
        z=compare(one(".9",".6"),one(".7",".3"))
        self.assertEqual(z["common"]["movement"],50)
        self.assertEqual(z["group_lower"],30)
        self.assertEqual(z["a"],-20)
        self.assertEqual(z["b"],30)
        self.assertEqual(z["common"]["shift"],10)
        self.assertEqual(z["crossed"]["shift"],-50)
        # Here the second changed interval lies inside the first.
        z=compare(one(".2",".5"),one(".9",".8"))
        self.assertEqual(z["common"]["movement"],70)
        self.assertEqual(z["crossed"]["movement"],70)
        self.assertEqual(z["group_lower"],70)

    def test_nonuniform_and_order(self):
        left=[("x","a",8,0,0,1,1),("x","b",8,0,1,0,1),("y","c",8,0,0,1,1)]
        right=[("x","a",8,0,1,0,1),("x","b",8,0,0,1,1),("y","c",8,0,1,0,1)]
        z=compare(left,reversed(right))
        self.assertFalse(z["equal_size"])
        self.assertEqual(z["a"],50)
        self.assertEqual(z["b"],50)
        self.assertEqual(z["common"]["forward"],75)
        self.assertEqual(z["common"]["reverse"],25)
        self.assertEqual(z["crossed"]["forward"],0)
        self.assertEqual(z["crossed"]["neither_to_both"],75)
        self.assertEqual(z["group_lower"],50)
        self.assertEqual(z["common"]["movement"],100)

    def test_invalid(self):
        a=one(1,0)
        for b in ([],a+a,one(0,0,b=1),one(1,0,o=0),one("bad",1),one(-1,0),
                  [("new","item",288,0,0,1,1)],[("pair","new",288,0,0,1,1)],
                  [("pair","item",144,0,0,1,1)]):
            with self.assertRaises(ValueError):compare(a,b)

    def test_clipping(self):
        z=compare(one("0.50000000000000000001","0",".5",".9"),
                  one("0.5","1.0","0.50","0.900"))
        self.assertEqual(z["a"],-F(1,10**18))
        self.assertEqual(z["b"],-40)
        self.assertEqual(z["common"]["movement"],40)

    def test_primary_and_repeat(self):
        for label,n,expected in (("familiar",1088,(51,48,-11,-8,22,1,0,0,92,84)),
                                 ("single",628,(31,37,-8,-14,16,0,0,1,61,54))):
            z=compare(*photos(label))
            self.assertEqual(z,compare(*photos(label,exchange=True)))
            h,j=z["common"],z["crossed"]
            got=(z["a"],z["b"],j["first"],j["second"],h["forward"],h["reverse"],
                 j["forward"],j["reverse"],h["movement"],z["group_lower"])
            self.assertEqual(tuple(t*n/100 for t in got),expected)

    def test_documents(self):
        for reader in ("7B","Smol"):
            d=compare(*pages(reader))
            self.assertLess(d["a"],0)
            self.assertGreater(d["b"],0)
            self.assertEqual(d["common"]["movement"],d["crossed"]["movement"])
            self.assertGreater(100*d["group_lower"],94*d["common"]["movement"])
        t=compare(*pages("Smol",exact=True))
        self.assertEqual(t["common"]["movement"],0)
        self.assertGreater(t["gain"],0)

    def test_four_roles(self):
        for label in ("familiar","single"):
            for order in ("PQ","VD"):
                x,y=[list(export(ROOT/"data",label,k)) for k in order]
                d=compare(x,y)
                e=compare(y,x)
                self.assertEqual(d["crossed"]["first"],e["crossed"]["second"])
                self.assertEqual(d["group_lower"],e["group_lower"])
                self.assertEqual(d["common"]["movement"],e["common"]["movement"])
                if label=="familiar" and order=="VD":
                    self.assertGreater(d["crossed"]["first"],0)
                    self.assertLess(d["crossed"]["second"],0)

    def test_command_line(self):
        with TemporaryDirectory() as w:
            p,q=(Path(w)/(t+".csv") for t in "PQ")
            for f,t in ((p,"0,1"),(q,"1,0")):
                f.write_text("group,request,width,B,M,C,O\n1,a,8,0,"+t+",1\n")
            result=subprocess.check_output([sys.executable,"-BS",str(ROOT/"prefix_pairing.py"),
                                            str(p),str(q),"--exact"])
            z=json.loads(result)
            self.assertEqual(z["common"]["shift"],"200")
            self.assertEqual(z["crossed"]["shift"],"0")
            self.assertEqual(z["gain"],"100")


if __name__=="__main__":
    unittest.main()
