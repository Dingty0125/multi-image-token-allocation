"""Rebuild the portion of the cross-run link observable from anonymous grades."""
from collections import Counter
import json
import unittest
from analysis.eight_choices import ROOT, INDEX, SIZES, load


class Links(unittest.TestCase):
    def test_anonymous_vectors(self):
        r=load(ROOT,"complete/fppair7","fill",293)
        report=json.loads((ROOT/"complete/links.json").read_bytes())
        self.assertEqual(set(report),{"familiar","single"})
        self.assertEqual(len(r),1716)
        shared=[j for j in range(18) if j not in (2,6,11,15)]
        for name,tag,cut in (("fmseen7","familiar",0),("fmnew7","single",136)):
            n,q=SIZES[tag]
            before=load(ROOT,"photo_match/"+name,tag,n)
            after=r[:1088] if tag=="familiar" else r[1088:]
            self.assertEqual(len(before),n*q)
            self.assertEqual(len(after),n*q)
            observed=Counter()
            t={key:Counter() for key in ("primary","exchange")}
            for i,(a,b) in enumerate(zip(before,after,strict=True)):
                self.assertEqual(a["fresh"],a["preview"])
                self.assertEqual(a["group"]+cut,b["group"])
                for k in ("display","iteration","annotated","swapped"):
                    self.assertEqual(a[k],b[k])
                if i%2==0:
                    observed.update(preview_pairs=1,score_drift=int(a["preview"]!=b["preview"]))
                for v in (a,b):
                    x,y=v["preview"]
                    self.assertEqual(v["slot"],int(y<x if i%2 else y>x))
                observed["slot_drift"]+=int(a["slot"]!=b["slot"])
                for key in t:
                    def bits(u):
                        return str(u["slot"])+"".join(
                            str(u[key]["score"][j]) for j in INDEX[u["slot"]] if j in shared)
                    x,y=bits(a),bits(b)
                    self.assertEqual(len(x),7)
                    self.assertEqual(len(y),7)
                    t[key][x+">"+y]+=1
                    observed["changed_selected_vectors"]+=int(x[1:]!=y[1:])
                    observed["requests_in_both_orders"]+=1
                    for j in shared:
                        for pfx in (("","selected_") if j in INDEX[a["slot"]] else ("",)):
                            observed[pfx[:-1] if pfx else "rows"]+=1
                            for old,new in (("score","grade"),("tie","tie"),
                                            ("cap","capped"),("length","generated")):
                                observed[pfx+new]+=int(a[key][old][j]!=b[key][old][j])
            expected=report[tag]
            for key,counts in t.items():self.assertEqual(dict(counts),expected[key])
            for k,v in observed.items():self.assertEqual(v,expected["counts"][k],(tag,k))
            self.assertEqual(observed["rows"],n*q*28)
            self.assertEqual(observed["selected"],n*q*12)


if __name__=="__main__":
    unittest.main()
