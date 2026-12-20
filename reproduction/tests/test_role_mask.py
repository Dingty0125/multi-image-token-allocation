"""Independent pairwise checks on causal bias rows with a cached suffix."""
from itertools import product
from math import log,inf
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
import unittest
from role_mask import example,inspect_mask

MODES="PVDQ"


def generate(tokens,weights,mode,step=lambda i:0):
    start=tokens.index("S")
    for i,t in enumerate(tokens):
        on=i>=start or (mode=="P" or (mode=="D" and t=="N") or (mode=="V" and t!="N"))
        row=[]
        for j in range(i+1):
            k=tokens[j]
            v=log(weights["LR".index(k)]/tokens.count(k)) if on and k in "LR" else 0
            row.append(v+step(i))
        yield row


def pair_error(rows,ref):
    cost=[]
    for row,truth in zip(rows,ref,strict=True):
        cost.append(max(abs((row[i]-row[j])-(a-b))
                        for i,a in enumerate(truth) for j,b in enumerate(truth)))
    return cost


class QueryMask(unittest.TestCase):
    def test_example(self):
        x=example()
        report=inspect_mask(**x)
        self.assertEqual(report["compatible"],["V"])
        self.assertEqual(report["first_mismatch"],dict(P=2,V=None,D=1,Q=1))
        self.assertAlmostEqual(report["max_pair_error"]["P"],log(3))
        for i,r in enumerate(x["mask"]):
            x["mask"][i]=[z+3*i-9 for z in r]
        self.assertEqual(inspect_mask(**x)["compatible"],["V"])
        # An unweighted last decoding row cannot be explained by a prefix mode.
        x["tokens"]+="S"
        x["mask"].append([0]*8)
        a=inspect_mask(**x)
        self.assertEqual(a["compatible"],[])
        self.assertEqual(a["first_mismatch"]["V"],7)

    def test_hidden_modes(self):
        for mode in MODES:
            t="NLNNRNS"
            result=inspect_mask(t,[1,1],generate(t,[1,1],mode))
            self.assertEqual(result["compatible"],list(MODES))
            t="NNLRSS"
            w=[1.5,0.5]
            a=inspect_mask(t,w,generate(t,w,mode))
            self.assertEqual(a["compatible"],list("PV" if mode in "PV" else "DQ"))
            t="LRSS"
            w=[5,5]
            self.assertEqual(inspect_mask(t,w,generate(t,w,mode))["compatible"],list(MODES))

    def test_cache_blocks(self):
        t="NLLNNRRNSSSS"
        w=[3,1]
        for mode in MODES:
            rows=list(generate(t,w,mode))
            for bound in ([8]*8+[11]*3+[12],[12]*12):
                for guard in [None,-inf]:
                    z=[r+[guard]*(n-len(r)) for r,n in zip(rows,bound,strict=True)]
                    self.assertEqual(inspect_mask(t,w,z)["compatible"],[mode])
                    z[0][-1]=0
                    with self.assertRaises(ValueError):inspect_mask(t,w,z)

    def test_boundary_and_tolerance(self):
        x=example()
        x["mask"][2][2]=.125
        self.assertEqual(inspect_mask(**x,tol=.125)["compatible"],["V"])
        self.assertEqual(inspect_mask(**x,tol=.124)["compatible"],[])
        y=inspect_mask(**x,tol=3)
        self.assertEqual(y["compatible"],list(MODES))

    def test_exact_residuals(self):
        from math import nextafter
        for v in (1.5,2.0):
            a=log(v)
            for t,gap,ok in ((1e-6,1e-6,True),(1e-6,nextafter(1e-6,inf),False),
                             (0.0,2.0**-60,False),(0.0,0.0,True)):
                y=inspect_mask("LRS",[v,1],[[0],[a,0],[a,gap,0]],tol=t)
                self.assertEqual(y["compatible"],list("PV") if ok else [])
                self.assertEqual(y["first_mismatch"]["P"],None if ok else 2)
                self.assertEqual(y["max_pair_error"]["V"],gap)

    def test_display_overflow(self):
        h=sys.float_info.max
        w=inspect_mask("LRS",[2,1],[[0],[0,h],[log(2),0,0]],tol=h)
        self.assertEqual(w["compatible"],["D","Q"])
        self.assertEqual(w["max_pair_error"]["P"],h)
        self.assertEqual(w["first_mismatch"]["V"],1)
        z=inspect_mask("LRS",[1,1],[[0],[h,-h],[0,0,0]],tol=h)
        self.assertEqual(z["compatible"],[])
        self.assertEqual(z["max_pair_error"],dict.fromkeys(MODES))
        self.assertEqual(z["first_mismatch"],dict.fromkeys(MODES,1))

    def test_against_all_pairs(self):
        rng=Random(56532)
        for m in MODES:
            for extra in product("LRN",repeat=3):
                t="RL"+"".join(extra)+"SS"
                weights=[2.5,1.5]
                rows=list(generate(t,weights,m,lambda i:rng.uniform(-8,8)))
                for row in rows:
                    if rng.random()<.2:row[-1]+=0.1
                tol=.03
                y=inspect_mask(t,weights,rows,tol=tol)
                for q in MODES:
                    marks=pair_error(rows,generate(t,weights,q))
                    self.assertAlmostEqual(y["max_pair_error"][q],max(marks))
                    bad=next((i for i,v in enumerate(marks) if v>tol),None)
                    self.assertEqual(y["first_mismatch"][q],bad)
                    self.assertEqual(q in y["compatible"],bad is None)

    def test_small_ratio(self):
        s=3*2.0**-1074
        a=log(s)-log(2)
        rows=[[0],[0,0],[a,a,0],[a,a,0,0]]
        self.assertEqual(inspect_mask("LLRS",[s,1],rows)["compatible"],["P","V"])
        for den in [3,4,7]:
            t="N"+"L"*den+"NRNS"
            # The quotient rounds incorrectly or vanishes in binary64.
            s=2.0**-1073
            want=log(s)-log(den)
            rows=[[want if c=="L" else 0.0 for c in t[:i+1]] for i in range(len(t))]
            self.assertEqual(inspect_mask(t,[s,1],rows)["compatible"],["P"])

    def test_validation(self):
        for field,values in (("tokens",("","NLNR","LS","RS","SLRS","LRNSR","LRQS",12)),
                              ("weights",([True,2],[0,1],[-1,1],[1],[2,2,2],{},[1,inf])),
                              ("mask",([[]],[[0]]*7,None,{},[[0]]))):
            for z in values:
                with self.assertRaises(ValueError):inspect_mask(**dict(example(),**{field:z}))
        for z in (-inf,inf,float("nan"),None,True,"1",2**53+1,-2**53-1,10**16+1,2**2000):
            x=example()
            x["mask"][3][1]=z
            with self.assertRaises(ValueError):inspect_mask(**x)
        for tol in [-1,True,float("nan"),inf]:
            with self.assertRaises(ValueError):inspect_mask(**example(),tol=tol)
        for bad in [example()["mask"][1:],example()["mask"][:-1],example()["mask"]+[[0]*8]]:
            with self.assertRaises(ValueError):inspect_mask(**dict(example(),mask=bad))

    def test_cli(self):
        cmd=[sys.executable,"-BS",str(Path(__file__).resolve().parents[1]/"role_mask.py")]
        for bad in ("9007199254740993","-1","1e999","1e-999",
                    "9_007_199_254_740_993","\u0661e-\u0669\u0669\u0669"):
            res=subprocess.run([*cmd,"--example","--tol",bad],capture_output=True)
            self.assertEqual((res.returncode,res.stdout),(2,b""))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"bias.json"
            y=example()
            for rc in (0,1,2):
                if rc==1:y["mask"][-1][0]=2
                if rc==2:y["mask"].pop()
                path.write_text(json.dumps(y))
                call=subprocess.run([*cmd,"--input",str(path)],capture_output=True)
                self.assertEqual(call.returncode,rc)
                if rc==2:self.assertFalse(call.stdout)
                else:self.assertEqual(json.loads(call.stdout)["compatible"],["V"] if not rc else [])
            complete=json.dumps(example()).replace("[[0]","[[0, -1e999]")
            tiny=json.dumps(example()).replace("[[0]","[[1e-999]")
            for bad in ('{"weights":[],"weights":[]}', '{"x":-Infinity}', '[]',complete,tiny):
                path.write_text(bad)
                call=subprocess.run([*cmd,"--input",str(path)],capture_output=True)
                self.assertEqual((call.returncode,call.stdout),(2,b""))
                self.assertNotIn(b"Traceback",call.stderr)


if __name__=="__main__":unittest.main()
