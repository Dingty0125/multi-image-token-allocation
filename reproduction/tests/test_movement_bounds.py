"""Exhaust integer tables, check fractional counterexamples, and replay the two-file protocol."""
import csv
from collections import Counter,defaultdict
from fractions import Fraction as F
from itertools import combinations_with_replacement
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import movement_bounds as mb
from analysis import movement as m

ROOT=Path(__file__).resolve().parents[1]


class Sharp(unittest.TestCase):
    def test_every_table(self):
        # Every cell multiset yields a complete nonnegative integer contingency table.
        for n in range(6):
            two=defaultdict(set)
            four=defaultdict(set)
            for edges in combinations_with_replacement(range(16),n):
                p=Counter(i//4 for i in edges)
                q=Counter(i%4 for i in edges)
                def bits(h):return h[2]+h[3],h[1]+h[3]
                def hist(h):return tuple(h[i] for i in range(4))
                a,c=bits(p)
                b,d=bits(q)
                w=sum(i//4!=i%4 for i in edges)
                two[(a,b,c,d)].add(w)
                four[(hist(p),hist(q))].add(w)
            for bits,values in two.items():
                self.assertEqual((min(values),max(values)),mb.two(n,*bits))
            for margins,values in four.items():
                self.assertEqual((min(values),max(values)),mb.four(*margins))

    def test_thresholds(self):
        p=[("A","id",24,0,.9,.6,1)]
        q=[("A","id",24,0,.7,.3,1)]
        item=m.panel(p,q)["all"]
        self.assertEqual(item["moved"],50)
        self.assertEqual(item["pooled"]["two"],[30,100])
        self.assertEqual(item["pooled"]["four"],[30,100])
        # The single row has no freedom once its two control successes are fixed.
        self.assertEqual(m.paired(p,q)[0]["A"],F(1,2))

    def test_equivalent_anchor_spellings(self):
        p=[("A","id","002","0","0.9","0.6","1")]
        q=[("A","id",2,"0.0","0.7","0.3","1.00")]
        self.assertEqual(m.panel(p,q)["all"]["moved"],50)
        for field,value in ((2,"3"),(3,"0.1"),(6,"0.99")):
            wrong=list(q[0])
            wrong[field]=value
            with self.assertRaises(ValueError):
                m.panel(p,[wrong])

    def test_unequal_sizes(self):
        p=[("a","r",1,0,1,0,1),("b","s",1,0,0,1,1),("b","t",1,0,0,1,1)]
        q=[("a","r",1,0,0,1,1),("b","s",1,0,1,0,1),("b","t",1,0,1,0,1)]
        values=m.panel(p,q)
        self.assertEqual(values["all"]["moved"],100)
        self.assertEqual(values["all"]["pooled"]["four"],[0,100])
        self.assertEqual(values["all"]["grouped"]["two"],[100,100])
        self.assertEqual(values["two"]["grouped"]["two"],[50,50])
        self.assertEqual(values["two"]["moved"],50)
        self.assertEqual(values["three"]["moved"],0)
        self.assertIsNone(values["three"]["percent"]["four"])

    def test_equal_gain_is_insufficient(self):
        p=[("a","a",4,0,1,0,1),("a","b",4,1,0,1,1)]
        q=[("a","a",4,1,1,0,1),("a","b",4,0,0,1,1)]
        a,b=[mb.summarize(rows) for rows in (p,q)]
        self.assertEqual(mb.bounds(a,b)["grouped"]["two"],(50,50))
        with self.assertRaisesRegex(ValueError,"B or O changed"):m.panel(p,q)


class Tool(unittest.TestCase):
    def test_roundtrip(self):
        with TemporaryDirectory() as d:
            paths=[]
            exe=[sys.executable,"-BS",str(ROOT/"movement_bounds.py")]
            for num,grades in enumerate(((0,.9,.6,1),(0,.7,.3,1))):
                src=Path(d)/f"{num}.csv"
                dst=src.with_suffix(".json")
                with src.open("w",newline="") as f:
                    w=csv.writer(f)
                    w.writerow(("group","request","width","B","M","C","O"))
                    w.writerow(("g","test-request",1,*grades))
                out=subprocess.check_output(exe+["--summarize",src,"--states"],cwd=d)
                self.assertNotIn(b"test-request",out)
                dst.write_bytes(out)
                paths.append(dst)
            obj=json.loads(subprocess.check_output(exe+paths,cwd=d))
            self.assertEqual(obj["grouped"]["two"],[30,100])

    def test_rejections(self):
        z=[("g","a",3,0,.5,.8,1)]
        u=mb.summarize(z,True)
        for name,v in (("gain","2"),("M","3"),("size",2),("both","0"),("M",.5),("gain","1/4")):
            b=mb.summarize(z,True);b["groups"]["g"][name]=v
            with self.assertRaises(ValueError):mb.bounds(u,b)
        with self.assertRaises(ValueError):mb.bounds(u,mb.summarize(z))
        with self.assertRaises(ValueError):mb.summarize(z+z)
        with self.assertRaises(ValueError):mb.summarize(z+[("g","a",4,0,.5,.8,1)])
        with self.assertRaises(ValueError):mb.unique([("A",1),("A",2)])


if __name__=="__main__":unittest.main()
