"""Independent CSV checks of the four treatment masks."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import gzip
import subprocess
import sys
import unittest

from onset_example import compare as compare_two
from role_compare import compare,from_paths,MODES,grade,convert
from role_example import export,compute


def data():
    # Equal group weights. The blank group contributes zero despite a perfect O.
    base=[("A","a",288,"0.25","1"),("A","b",288,"0","1"),("B","c",288,"1","1")]
    controls=[(("0.75","0.50"),("0.5","0.75")),((1,0),(1,0)),
              ((0,1),(1,0)),((1,0),(0,1))]
    return [[(g,x,w,b,*(batch[i] if i<2 else (1,0)),o)
            for i,(g,x,w,b,o) in enumerate(base)] for batch in controls]


class Compare(unittest.TestCase):
    def test_split(self):
        tables=data()
        a=compare(tables)
        self.assertEqual(a["gain"],F(175,4))
        self.assertEqual(a["levels"],{"P":0,"V":F(175,4),"D":F(25,4),"Q":F(-25,4)})
        self.assertEqual(sum(a["joint"].values()),a["gain"])
        # Both requests keep their cell on the middle quarter, (0.5,0.75].
        self.assertEqual(a["different"]["total"],F(125,4))
        self.assertEqual(a["same"]["total"],F(25,2))
        x=compare_two(tables[0],tables[-1])
        self.assertEqual(float(a["gain"]/100),x["gain"])
        self.assertTrue(compare([list(reversed(v)) for v in tables],tables)["exchange_checked"])

    def test_signed_partition(self):
        # One group contributes at 25 points per request, the other at 50.
        a=compare(data())
        self.assertEqual([a["overall"][k] for k in MODES],[50,100,50,50])
        for k,x in (a["levels"]|a["contrasts"]).items():
            self.assertEqual(x+a["outside"][k],a["overall"][k])
        self.assertEqual(a["outside"]["V-P"],F(25,4))
        self.assertEqual(a["outside"]["D-P"],F(-25,4))
        self.assertEqual(a["outside"]["Q-D"],F(25,2))
        # Thresholds on one request can contribute to both parts, even with opposite signs across requests.
        rows=[[("g","x",1,".25",m,c,".5"),("g","y",1,1,0,1,0)]
              for m,c in ((1,0),(".5",".25"),(".25",0),(0,1))]
        r=compare(rows)
        self.assertEqual([r["overall"][k] for k in MODES],[0,F(-75,2),F(-75,2),-100])
        self.assertEqual([r["levels"][k] for k in MODES],[F(25,2),F(25,2),0,F(-25,2)])
        self.assertEqual([r["outside"][k] for k in MODES],[F(-25,2),-50,F(-75,2),F(-175,2)])
        self.assertEqual(r["outside"]["V-P"],F(-75,2))

    def test_every_joint(self):
        by_mode=[[] for _ in MODES]
        for index,combo in enumerate(product(range(4),repeat=4)):
            for i,code in enumerate(combo):
                by_mode[i].append(("k",str(index),12,0,code//2,code%2,1))
        x=compare(by_mode)
        one=F(100,256)
        self.assertEqual(x["different"],dict(total=192*one,visual=12*one,other=12*one,rest=168*one))
        self.assertEqual(x["same"],dict(total=64*one,V=48*one,D=48*one,either_departs=60*one))
        self.assertEqual(len(x["joint"]),256)
        self.assertTrue(all(z==one for z in x["joint"].values()))
        self.assertEqual(sum(map(abs,x["contrasts"].values())),0)

    def test_reject(self):
        for j,value in ((0,"C"),(1,"d"),(2,384),(3,"1"),(4,"1.0000000000000000001"),
                        (5,"NaN"),(6,"0.99999999999999999999999")):
            x=data()
            row=list(x[2][0]);row[j]=value
            x[2][0]=row
            with self.assertRaises(ValueError):compare(x)
        x=data()
        x[3].append(x[3][0])
        with self.assertRaises(ValueError):compare(x)
        y=data()
        y[-1][-1]=("B","c",288,1,0,1,1)
        with self.assertRaises(ValueError):compare(data(),y)

    def test_resolution(self):
        x=grade("1e-330",1)
        self.assertEqual(F(convert(x,True)),F(1,10**330))
        with self.assertRaisesRegex(ValueError,"exact"):convert(x,False)
        with self.assertRaisesRegex(ValueError,"row 2"):grade("1e-1000000000000",2)
        table=[[("x","a",2,0,0,0,1)] for k in MODES]
        for i in (1,2):
            alt=[r[:] for r in table]
            alt[i]=[("x","a",2,0,1,0,1)]
            a=compare(alt)["same"]
            self.assertEqual((a["V"],a["D"],a["either_departs"]),
                             (100,0,100) if i==1 else (0,100,100))

    def test_heading(self):
        from test_prefix_roles import fake
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake(root,"visual")
            p=root/"prefix_roles"/"qrnew7.json.gz"
            obj=json.loads(gzip.decompress(p.read_bytes()))
            for i,r in enumerate(obj["examples"]):
                r["primary"]["score"]=[0]*22
                r["exchange"]["score"]=[0]*22
                if i==0:
                    z=r["exchange"]["score"]
                    z[16]=z[18]=z[19]=z[21]=z[0]=z[2]=1
            p.write_bytes(gzip.compress(json.dumps(obj).encode(),mtime=0))
            here=Path(__file__).resolve().parents[1]
            output=subprocess.check_output([sys.executable,"-BS",str(here/"role_example.py"),
                                            "--data",tmp]).decode()
            self.assertIn("primary  0 gains",output)
            self.assertIn("exchange  1 gain",output)

    def test_export_guard(self):
        from test_prefix_roles import fake
        here=Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake(root,"other")
            (root/"prefix_roles"/"qrnew7.json.gz").rename(root/"held.json.gz")
            call=[sys.executable,"-BS",str(here/"role_example.py"),"--data",tmp,"--export"]
            for panel,mode in (("familiar","P"),("single","Q"),("familiar","Z"),("invalid","D")):
                r=subprocess.run([*call,panel,mode],capture_output=True)
                self.assertNotEqual(r.returncode,0)
                self.assertEqual(r.stdout,b"")
                self.assertNotIn(b"Traceback",r.stderr)
                self.assertIn(b"error",r.stderr)

    def test_no_gain(self):
        t=[[("C","x",1,1,0,1,0)]]*4
        a=compare(t)
        self.assertEqual(a["gain"],0)
        self.assertFalse(a["joint"])
        self.assertEqual(a["overall"],a["outside"])
        self.assertEqual(a["overall"]["V"],-100)

    def test_damaged_second_archive(self):
        from test_prefix_roles import fake
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake(root,"visual")
            path=root/"prefix_roles"/"qrnew7.json.gz"
            # A complete gzip header followed by a reserved DEFLATE block type.
            path.write_bytes(gzip.compress(b"",mtime=0)[:10]+b"\x07"+bytes(8))
            program=Path(__file__).resolve().parents[1]/"role_example.py"
            run=subprocess.run([sys.executable,"-BS",str(program),"--data",tmp,
                                "--export","familiar","V"],capture_output=True)
            self.assertEqual(run.returncode,2)
            self.assertEqual(run.stdout,b"")
            self.assertIn(b"invalid compressed data",run.stderr)
            self.assertNotIn(b"Traceback",run.stderr)

    def test_example(self):
        from test_prefix_roles import fake
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake(root,"visual")
            packet=compute(root)
            for name,label in (("qrseen7","familiar"),("qrnew7","single")):
                first=[list(export(root,label,k)) for k in MODES]
                x=compare(first)
                expected=packet[name]["primary"]
                for key,h in x["levels"].items():
                    self.assertAlmostEqual(float(h),expected["modes"][key][3])
                self.assertEqual(x["joint"],{k:F(100*n,packet[name]["requests"])
                                             for k,n in expected["joint"].items()})
            here=Path(__file__).resolve().parents[1]
            paths=[]
            for mode in MODES:
                f=root/(mode+".csv")
                with f.open("xb") as dest:
                    subprocess.run([sys.executable,"-BS",str(here/"role_example.py"),
                                    "--data",tmp,"--export","single",mode],stdout=dest,check=True)
                paths.append(str(f))
            self.assertEqual(compare(list(from_paths(paths))),x)
            call=[sys.executable,"-BS",str(here/"role_compare.py"),*paths,"--exchange"]
            run=subprocess.run([*call,*paths],capture_output=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn("separate",run.stderr.decode())
            second=[]
            for mode in MODES:
                f=root/("swap-"+mode+".csv")
                with f.open("xb") as dest:
                    subprocess.run([sys.executable,"-BS",str(here/"role_example.py"),
                                    "--data",tmp,"--export","single",mode,"--exchange"],stdout=dest,check=True)
                second.append(str(f))
            report=subprocess.check_output([*call,*second,"--exact"])
            self.assertEqual(F(json.loads(report)["gain"]),x["gain"])


if __name__=="__main__":unittest.main()
