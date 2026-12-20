"""Structural tests for the four query treatments. The generated mixed modes are synthetic."""
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json
import unittest
import numpy as np
from analysis import prefix_roles as a


def fake(root,mode):
    # Copied endpoint cells test indexing, not model performance. No mixed-mode readings are used.
    def save(f,obj):
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_bytes(gzip.compress(json.dumps(obj,allow_nan=False).encode(),mtime=0))
    data=a.ROOT/"photo_match"
    save(root/"photo_match"/"preview.json.gz",a.get(data/"preview.json.gz"))
    for key,(old,label,n,m) in a.GRIDS.items():
        prev=a.get(data/(old+".json.gz"))
        save(root/"photo_match"/(old+".json.gz"),prev)
        now=dict(prev,name=key,examples=[])
        directions=a.get(data/"preview.json.gz")["prior" if label=="familiar" else "single"]
        for i,r in enumerate(prev["examples"]):
            def simulated(z):
                order=[5,7,3,1]
                late=[j+9 for j in order]
                middle=order+late if mode=="visual" else late+order
                return [int(z[j]) for j in order+middle+late+[0,4,8,9,13,17]]
            x={k:simulated(r["primary"][k]) for k in a.FIELDS}
            row=dict(group=r["group"],iteration=r["iteration"],display=r["display"],
                     annotated=r["annotated"],repeated=r["repeated"],slot=r["slot"],preview=r["preview"],
                     preview_logits=deepcopy(directions[i//2]),fresh=r["fresh"],rotation=r["group"]%4,previous=r["primary"]["score"],primary=x,
                     exchange=deepcopy(x),layout_diff={k:[0]*22 for k in a.DRIFT},
                     history_diff={k:[0]*14 for k in a.DRIFT})
            now["examples"].append(row)
        save(root/"prefix_roles"/(key+".json.gz"),now)


class Estimates(unittest.TestCase):
    def test_levels(self):
        for bits in product((0,1),repeat=10):
            g,*other=a.terms(bits)
            self.assertEqual(g,int(bits[:2]==(0,1)))
            p,v,d,q=(x-y if g else 0 for x,y in zip(bits[2::2],bits[3::2],strict=True))
            self.assertEqual(other,[p,v,d,q,q-v,d-p,q-d,v-p])
            self.assertEqual([a.COUNT[j]*g for j in a.state(bits)],other[:4])
        self.assertEqual(a.indices(0),(17,18,0,1,4,5,8,9,12,13))
        self.assertEqual(a.indices(1),(17,16,2,3,6,7,10,11,14,15))

    def test_gain_redefined(self):
        # A marked baseline can erase a four-mode switch. It cannot free one copy of B alone.
        u=(-1,1,0,1,0,1,1,0,1,0)
        lo,hi=a.extremes(u)
        self.assertEqual(lo,(0,-1,-1,0,0,0,0,0,0))
        self.assertEqual(hi,(1,0,0,1,1,2,2,0,0))
        self.assertEqual(a.extremes((-1,)*10),((0,)+(-1,)*4+(-2,)*4,(1,)*5+(2,)*4))

    def test_exact_boundaries(self):
        # All draws of two observations from {0,2} have mean deviation at most one.
        # Choose the last maximum. The 2-point endpoint is equal, not above.
        t=np.array([[0,2,3,0,0,-2,-3,-1],[2,4,5,0,0,0,-1,1]])
        v,meta=a.simultaneous([t],draws=1000,order=1000)
        self.assertEqual(meta["calibrated"],6)
        self.assertEqual(v[0]["low"],0.)
        self.assertFalse(v[0]["above_zero"])
        self.assertEqual(v[1]["low"],2.)
        self.assertFalse(v[1]["above_two"])
        self.assertTrue(v[2]["above_two"])
        self.assertEqual(v[5]["high"],0.)
        self.assertFalse(v[5]["below_zero"])
        self.assertTrue(v[6]["below_zero"])
        self.assertIsNone(v[3]["low"])
        self.assertFalse(v[3]["above_zero"])

    def test_joint_family(self):
        x=np.array([[i*j%5 for j in range(8)] for i in range(9)],dtype=float)*12.5
        y=x[2:]*2
        terms,meta=a.simultaneous([x,y],2000,1900)
        self.assertEqual(len(terms),16)
        rng=np.random.default_rng(a.SEED)
        v=[]
        for w in (x,y):
            samples=w[rng.integers(len(w),size=(2000,len(w)),dtype=np.int64)].mean(axis=1)
            sd=samples.std(0,ddof=1)
            v.extend(np.abs((samples[:,j]-w[:,j].mean())/s) for j,s in enumerate(sd) if s>0)
        self.assertAlmostEqual(sorted(np.max(v,axis=0))[1899],meta["critical"])

    def test_end_to_end(self):
        for mode in a.MATCHES:
            with TemporaryDirectory() as tmp:
                root=Path(tmp)
                fake(root,mode)
                for k,expected in zip(a.GRIDS,[(131,92,-59,40),(87,61,-45,23)],strict=True):
                    item,table=a.panel(root,k)
                    s=item["primary"];z=s["totals"]
                    self.assertEqual((z["gain"],s["changes"][mode],z["P"],z["Q"]),expected)
                    self.assertEqual(s["stable"]["either"],0)
                    self.assertEqual(sum(item["history"]["different"].values()),0)
                    self.assertTrue(item["same_grades"])
                    self.assertEqual(item["primary"],item["exchange"])
                    unused=(6,7) if mode=="visual" else (4,5)
                    self.assertTrue(np.all(table[:,unused]==0))
                    i,j=(0,3) if mode=="visual" else (3,0)
                    self.assertTrue(np.array_equal(table[:,[1,2]],table[:,[i,j]]))

    def test_common_shift(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake(root,"visual")
            key="qrnew7"
            dst=root/"prefix_roles"/(key+".json.gz")
            data=a.get(dst)
            for r in data["examples"][:2]:
                r["preview_logits"]=[[x+1 for x in pair] for pair in r["preview_logits"]]
            dst.write_bytes(gzip.compress(json.dumps(data).encode(),mtime=0))
            result=a.panel(root,key)[0]["preview"]
            self.assertEqual((result["changed_logits"],result["changed_cues"],result["max_logit_change"]),
                             (4,1,1.))
            self.assertEqual((result["changed_margin_cues"],result["score_changes"],result["choice_changes"]),
                             (0,0,0))
            data["examples"][1]["preview_logits"][0][0]+=1
            data["examples"][1]["fresh"][0]+=1
            dst.write_bytes(gzip.compress(json.dumps(data).encode(),mtime=0))
            with self.assertRaises(AssertionError):a.panel(root,key)

    def test_invalid_drift(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake(root,"visual")
            prior=a.get(root/"photo_match"/"fmnew7.json.gz")["examples"][:1]
            packet=a.get(root/"prefix_roles"/"qrnew7.json.gz")["examples"][:1]
            for which in ("layout_diff","history_diff"):
                for changed in (("pred",),("tie","gaps"),("margin","gaps"),
                                ("generated","gaps","tokens"),("capped","tokens"),
                                ("first","margin","first_logits","gaps")):
                    x=deepcopy(packet)
                    for k in changed:x[0][which][k][0]=1
                    with self.assertRaises(AssertionError):a.drift(x,which,prior)
                x=deepcopy(packet)
                x[0]["primary"]["tie"][0]^=1
                x[0][which]["tie"][0]=1
                with self.assertRaises(AssertionError):a.drift(x,which,prior)

    def test_vetoes(self):
        flags={"P":[-4,-1],"V":[-3,-1],"D":[1,3],"Q":[1,4],
               "Q-V":[3,7],"D-P":[3,7],"V-P":[-2,3],"Q-D":[-2,3]}
        side=dict(flagged=dict(ranges=flags),records=100)
        x=dict(same_grades=True,primary=deepcopy(side),exchange=deepcopy(side))
        v={k:dict(below_zero=t<0,above_zero=s>0,above_two=s>2) for k,(s,t) in flags.items()}
        def ok():return a.decision(x,v)["visual"]["passed"]
        self.assertTrue(ok())
        x["same_grades"]=False
        self.assertFalse(ok())
        x["same_grades"]=True
        v["D"]["above_zero"]=False
        self.assertFalse(ok())
        v["D"]["above_zero"]=True
        x["exchange"]["flagged"]["ranges"]["D-P"][0]=2
        self.assertFalse(ok())


if __name__=="__main__":unittest.main()
