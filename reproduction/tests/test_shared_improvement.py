"""Functional checks of the three-policy reader for custom and bundled grades."""
from fractions import Fraction as F
from io import StringIO
from unittest import TestCase

import shared_improvement as m


class OverlapTest(TestCase):
    def custom(self,s,**kw):
        return m.report(m.table(StringIO("group,request,baseline,reference,candidate\n"+s),m.CUSTOM),**kw)["totals"]

    def test_shared_and_other(self):
        r=self.custom("0,1,0,1,1\n1,1,0,1,0\n2,1,0,0,1\n3,1,1,1,0",counts=True)
        self.assertEqual((r["share"],r["net_ratio"]),("1/2","1/2"))
        self.assertEqual([r[k] for k in ("gain","kept","missed","extra","cand_lost","credit")],["2","1","1","1","1","0"])

    def test_empty_gain_and_zero_net(self):
        a=self.custom("a,1,1,0,1")
        self.assertIsNone(a["share"])
        self.assertIsNone(a["net_ratio"])
        b=self.custom("x,1,0,1,1\nx,2,1,0,1")
        self.assertEqual(b["share"],"1")
        self.assertIsNone(b["net_ratio"])

    def test_weighting(self):
        raw="0,0,0.2,0.8,0.5\n0,1,0,0,1\n1,1,0,1,1"
        a=self.custom(raw)
        b=self.custom(raw,weight="groups")
        self.assertEqual(F(a["share"]),F(13,16))
        self.assertEqual(F(b["share"]),F(23,26))
        self.assertEqual(F(b["gain"]),65)
        self.assertGreater(F(b["net_ratio"]),1)

    def test_reverse_and_zeros(self):
        result=self.custom("1,1,0,0,1")
        self.assertIsNone(result["volume_ratio"])
        self.assertEqual(result["reverse_share"],"0")
        result=self.custom("1,1,0,1,0")
        self.assertEqual(result["volume_ratio"],"0")
        self.assertIsNone(result["reverse_share"])
        for x in ("1,1,0,1,1\n1,2,0,1,0","0,1,1/3,1/2,3/4"):
            p=self.custom(x)
            self.assertEqual(F(p["reverse_share"])*F(p["volume_ratio"]),F(p["share"]))

    def test_text_ratio_precision(self):
        for gain,candidate,want in (("1e-320","1","1"+"0"*322+".00%"),("1","0.00005","0.00%"),
                                    ("1","0.00015","0.02%")):
            raw=[("A","1",(F(0),F(gain),F(candidate)))]
            msg=m.format_report("CSV",m.CUSTOM,m.report(raw))
            self.assertIn("("+want+" of the amount",msg)

    def test_all_binary_tables(self):
        from itertools import combinations_with_replacement,product
        from collections import defaultdict
        for size in range(1,8):
            sets=defaultdict(set)
            for tab in combinations_with_replacement(tuple(product((0,1),repeat=3)),size):
                margins=[F() for i in range(7)]
                for b,h,z in tab:m.accumulate(margins,F(1),b,h,z)
                sets[tuple(margins)].add(sum(b==0 and h==z==1 for b,h,z in tab))
            for values,s in sets.items():
                low,high=m.pairwise_bounds(*values)
                self.assertEqual(s,set(range(int(low),int(high)+1)))

    def test_common_threshold(self):
        from itertools import product
        for a,b,c in product(range(5),repeat=3):
            continuous=[F()]*7
            m.accumulate(continuous,F(1),F(a,4),F(b,4),F(c,4))
            binary=[F()]*7
            for t in range(1,5):
                m.accumulate(binary,F(1,4),int(a>=t),int(b>=t),int(c>=t))
            self.assertEqual(continuous,binary)

    def test_grouped_margins(self):
        for name,n in (("photos",1),("7B",0),("Smol",3),("7B-exact",0),("Smol-exact",0)):
            d=m.bundled(name)
            self.assertEqual(d["bounds"]["unresolved"],n)
            if name=="photos":
                self.assertEqual(d["bounds"]["pooled"],["297","356"])
                self.assertEqual(d["bounds"]["grouped"],["327","328"])
            if n==0:self.assertEqual(d["bounds"]["grouped"],[d["totals"]["kept"]]*2)
        for subset,n,g,r in (("supported",2364,275,227),("other",768,114,101)):
            x=m.bundled("photos",subset)
            self.assertEqual((x["records"],x["totals"]["gain"],x["totals"]["kept"]),(n,str(g),str(r)))
        with self.assertRaises(ValueError):m.bundled("7B","other")

    def test_rejections(self):
        for text in ("","1,1,0,1,1\n1,1,0,1,0","1, 2,0,1,0","1,2,1.1,0,0","0,0,,0,0","0,0,1,0","0,0,1/0,0,1"):
            with self.assertRaises(ValueError):self.custom(text)
        with self.assertRaises(ValueError):self.custom("0,0,1/2,1,0",counts=True)
        with self.assertRaises(ValueError):self.custom("0,0,0,1,1",weight="groups",counts=True)
        with self.assertRaises(ValueError):m.table(StringIO("group,request,A,A,T\n"),("A","B","T"))

    def test_renamed_columns(self):
        stream=StringIO("group,request,X,B,Z,Hard,O\nx,1,1,0,1,1,0")
        r=m.report(m.table(stream,m.PAPER),"rows",True)
        self.assertEqual(r["totals"]["kept"],"1")
        with self.assertRaises(ValueError):m.select(("B","A","C"),[],("C","C","B"))
