"""Independent controls for two prompt grids. No reader or stored outcomes."""
from fractions import Fraction as F
import csv
import gzip
import io
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import random

from factor_example import FULL
from switch_effects import full_file
from prompt_change import compare
from hint_choices import check,readings


def grid(spec):
    f=io.StringIO()
    dest=csv.writer(f)
    dest.writerow(FULL)
    for row in spec:dest.writerow(row)
    f.seek(0)
    return list(full_file(f))


def summarize(y):
    b,o=y[0],y[7]
    outcome={"B":b,"O":o,"gain":max(F(0),o-b),"loss":max(F(0),b-o)}
    for key,l,r in [("PP",3,4),("QQ",1,6),("QP",1,4),("PQ",3,6)]:
        outcome[key]=max(F(0),min(y[l],o)-b)-max(F(0),min(y[r],o)-b)
    outcome["D"]=outcome["QQ"]-outcome["PP"]
    return outcome


class Shift(unittest.TestCase):
    def test_binary(self):
        for lo,hi in product(range(2),repeat=2):
            a=(0,0,0,1,0,0,1,lo)
            b=(0,1,0,0,1,0,0,hi)
            r=compare(grid([("x","q",288,*a)]),grid([("x","q",288,*b)]))
            k={(1,1):"kept",(0,1):"arrivals",(1,0):"departures",(0,0):"neither"}[lo,hi]
            self.assertEqual(r["mass"]["parts"][k]["change"],2*(lo+hi))
            self.assertEqual(r["points"]["change"]["D"],200*(lo+hi))

    def test_partial(self):
        rng=random.Random(261456)
        def side():
            return grid([(c,f"r{i}",288,*[rng.randrange(11)/10 for _ in range(8)])
                         for i,c in enumerate("abbcccc")])
        first=side()
        second=side()
        output=compare(first,reversed(second))
        for key,records in [("before",first),("after",second)]:
            for unit in ("mass","points"):
                expected=output[unit][key]
                for name,value in expected.items():
                    v=sum(summarize(y)[name]*(w if unit=="points" else 1) for _,_,_,w,y in records)
                    self.assertEqual(v,value)
        # Independent midpoint sum on a tenths grid, including overlap with
        # changed control answers. Group sizes 1, 2, 4 must not be pooled.
        counts={k:[F(0),F(0)] for k in output["points"]["parts"]}
        for (g,_,_,w,u),(_,_,_,_,v) in zip(first,second,strict=True):
            self.assertEqual(w,F(100,3*"abbcccc".count(g)))
            for i in range(10):
                a,b=[summarize([int(z>F(2*i+1,20)) for z in vec]) for vec in (u,v)]
                label=("neither","arrivals","departures","kept")[int(a["gain"]*2+b["gain"])]
                counts[label][0]+=w/10
                counts[label][1]+=w*(b["D"]-a["D"])/10
        for label,(n,x) in counts.items():
            self.assertEqual(output["points"]["parts"][label]["size"],n)
            self.assertEqual(output["points"]["parts"][label]["change"],x)

    def test_alignment(self):
        z=["a","q",288]+[1]*8
        for j,bad in [(0,"b"),(1,"u"),(2,144),(6,"1.1"),(7,"N/A")]:
            y=z.copy()
            y[j]=bad
            with self.assertRaises(ValueError):compare(grid([z]),grid([y]))
        with self.assertRaises(ValueError):compare(grid([z]),grid([z,z]))


class Isolation(unittest.TestCase):
    def test_opposite_stays_on_prediction(self):
        records=[]
        for i,d,j,w in product(range(174),range(2),range(2),range(4)):
            slot=0 if not i else 1^j
            raw=[0]*18
            # Label 111 correct only in the word matching the prediction.
            p=8 if not slot else 0
            raw[p]=raw[p+9]=int(w==2+slot)
            raw[8-p]=raw[17-p]=int(w==3-slot)
            records.append(dict(group=i,display=d,iteration=j,word=w,annotated=1-slot,slot=slot,
                                preview=[0.,float(i)],primary={"score":raw},exchange={"score":raw}))
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"hint").mkdir()
            r=p/"hint/hteval7.json.gz"
            def write():
                r.write_bytes(gzip.compress(json.dumps(dict(name="hteval7",panel="hint",
                     blocks=174,exchange="all",examples=records)).encode()))
            write()
            self.assertEqual(check(p)["misses"],696)
            self.assertEqual(check(p)["ties"],4)
            for alt,k in product((False,True),"UNAX"):
                z=list(readings(p,k,alt))
                self.assertEqual(sum(v[-1] for v in z),696*int(k=="A"))
            choices=check(p,True)
            for q in records:q["annotated"]^=1
            write()
            self.assertEqual(check(p,True),choices)
            self.assertEqual(check(p)["misses"],0)
            records[2]["preview"]=[1.,1.]
            write()
            with self.assertRaises(AssertionError):check(p)


if __name__=="__main__":unittest.main()
