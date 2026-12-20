"""Independently test the one-width comparison and its dependency-free entry point."""
import unittest
from fractions import Fraction
from math import isclose
from pathlib import Path
import json
import random
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT
from onset_example import compare,example


def reject(a,b):
    try:
        compare(a,b)
    except ValueError:
        return
    raise AssertionError("accepted inconsistent rows")


def compare_ids():
    a,b=example()
    x=compare(a,b)
    assert compare(a[::-1],b)==compare(a,b[::-1])==x
    assert x["counts"]==[[7,0,9,0],[6,18,24,25],[1,1,9,0],[0,1,23,10]]
    assert round(1088*x["change"])==107
    assert round(1088*x["changed"])==90
    assert round(1088*x["direct_contribution"])==46
    reject(a,b[:-1])
    reject(a,[*b,b[0]])
    for i,v in ((0,"different"),(1,"extra"),(2,96),(3,1-b[0][3]),(4,2),(5,"nan"),(6,1-b[0][6])):
        alt=list(b[0])
        alt[i]=v
        reject(a,[alt,*b[1:]])
    one=[("g","id",288,1,0,0,1)]
    assert compare(one,one)["gain"]==0


def fractional():
    gen=random.Random(261397)
    for _ in range(40):
        w=[[Fraction(0) for _ in range(4)] for _ in range(4)]
        p,q=[],[]
        # Shared score thresholds on a sixteenth grid. Each group gets equal weight.
        for g,n in enumerate((1,3,7,18)):
            for i in range(n):
                base,observed,u,v,s,t=[gen.randrange(17) for j in range(6)]
                for dest,m,c in ((p,u,v),(q,s,t)):
                    dest.append((str(g),str((g,i)),288,base/16,m/16,c/16,observed/16))
                for tick in range(base+1,observed+1):
                    j=2*(u>=tick)+(v>=tick)
                    k=2*(s>=tick)+(t>=tick)
                    w[j][k]+=Fraction(1,64*n)
        gen.shuffle(q)
        out=compare(p,q)
        assert out["weighted"]==[list(map(float,r)) for r in w]
        assert not out["binary"] and 'counts' not in out
        assert isclose(out["direct_contribution"],float(2*(w[1][2]-w[2][1])),abs_tol=1e-15)


def cli():
    cmd=[sys.executable,"-BS","onset_example.py"]
    raw=subprocess.check_output(cmd,cwd=SRC,text=True)
    assert "Visual prefix M 45 C 107" in raw and "Question M 100 C 55" in raw
    assert "Gains 134 Moved 90" in raw and "M minus C on gains -62 to 45" in raw
    with tempfile.TemporaryDirectory() as work:
        files=[]
        for name in "PQ":
            path=Path(work)/(name+".csv")
            data=subprocess.check_output(cmd+["--export",name],cwd=SRC)
            path.write_bytes(data)
            assert len(data.splitlines())==1089
            files.append(str(path))
        out=json.loads(subprocess.check_output(cmd+files,cwd=SRC))
        assert out==compare(*example())



class OnsetExamples(unittest.TestCase):
    def test_identifiers(self):
        compare_ids()

    def test_unequal_groups(self):
        fractional()

    def test_command(self):
        cli()

    def test_affine_head(self):
        from analysis.onset_order import analyze
        result=analyze()
        self.assertEqual(result['answers'],{'P':'0011','Q':'0101'})
        self.assertGreater(result['margin'],1/16)

    def test_movement(self):
        from onset_example import photo_bounds
        out=compare(*example())
        self.assertEqual(photo_bounds(out["counts"]),(4,17,23,65))
        # Verify the per-cell inequalities on all 16 unit transitions. The
        # aggregate inequalities then follow for arbitrary nonnegative mass.
        values=(0,-1,1,0)
        for i in range(4):
            for j in range(4):
                f=int((i,j)==(1,2))
                r=int((i,j)==(2,1))
                moved=int(i!=j)
                self.assertLessEqual(int(i==1)+int(j==2)-1,f-r)
                self.assertLessEqual(f-r,min(int(i==1),int(j==2)))
                self.assertLessEqual(values[j]-values[i],2*(f-r)+moved-f-r)
                self.assertLessEqual(2*(f-r)+moved-f-r,moved+f-r)

    def test_widths(self):
        from analysis.onset_exact import analyze
        result=analyze()
        self.assertEqual(result['distinct'],20)
        self.assertEqual(result['free_binary_patterns'],1<<20)


if __name__=="__main__":
    unittest.main()
