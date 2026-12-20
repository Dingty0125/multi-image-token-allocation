"""Necessity and sufficiency checks for a union of extra score lookups."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
import io
from itertools import product
import json
import unittest

import anchor_screen as anchor
import extra_readings as access
import factor_example as source
import switch_effects as fx


def inputs(samples):
    data=[((str(g),"r"+str(n),288),row,0) for n,(g,row) in enumerate(samples)]
    known=anchor.linked(*(source.columns(data,k) for k in "PQ"))
    full=list(fx.full(source.columns(data,"full")))
    return known,full


def score(samples):
    weights=Counter(g for g,_ in samples)
    total=lambda:dict.fromkeys("KJS",F(0))
    singles=total()
    removals=total()
    fixed={"QP":F(0),"PQ":F(0)}
    for g,row in samples:
        value=[F(str(v)) for v in row]
        edges=sorted({F(0),F(1),*value})
        for a,b in zip(edges,edges[1:]):
            x=[int(v>=b) for v in value]
            w=100*(b-a)/(len(weights)*weights[g])
            if x[7] and not x[0]:
                for n,i in zip("KJS",(4,2,1)):
                    singles[n]+=w*x[i]
                    removals[n]+=w*(1-x[7-i])
            if x[5] and not x[0]:fixed["QP"]+=w*(x[1]-x[4])
            if x[7] and not x[2]:fixed["PQ"]+=w*(x[3]-x[6])
    marginal=tuple((singles[a]-singles[b]+removals[a]-removals[b])/2
                   for a,b in (("S","K"),("S","J"),("K","J")))
    return dict(singles=singles,removals=removals,marginals=marginal,fixed=fixed,combined=(marginal,fixed))


class LookupTests(unittest.TestCase):
    def compare(self,examples):
        rows,table=inputs(examples)
        expected=score(examples)
        actual=fx.evaluate(table)["corrections"]
        demand=access.needs(rows)
        for k,(_,row) in enumerate(examples):
            for j in (2,5):
                cases=[]
                for new in (0,1):
                    z=deepcopy(examples)
                    v=list(row);v[j]=new
                    z[k]=(examples[k][0],v)
                    cases.append(score(z))
                for mode in (*access.TASKS,"fixed"):
                    # Pointwise necessity. Other records and every other grade are unchanged.
                    self.assertEqual(("r"+str(k),format(j,"03b")) in demand[mode],
                                     cases[0][mode]!=cases[1][mode])
        for mode in access.TASKS:
            manifest=access.fill_from_grid(rows,mode,table)
            report=access.evaluate(rows,mode,manifest)
            self.assertEqual(report["gain"],actual["eligible"])
            self.assertEqual(report["grade_requests"],len(demand[mode]))
            for key in ("singles","removals"):
                if key in report:self.assertEqual(report[key],expected[key])
            if mode in ("marginals","combined"):self.assertEqual(report["corrections"],actual)
            if mode=="combined":self.assertEqual(report["fixed_points"],expected["fixed"])

    def test_binary(self):
        for y in product((0,1),repeat=8):self.compare([(0,y)])

    def test_partial_and_groups(self):
        self.compare([(0,[.2,.35,.6,.9,.1,.2,.6,.7]),
                      (0,[.7,1,.4,.6,.3,1,.2,.4]),
                      (1,[0,.1,.4,.5,.7,.8,1,.9]),
                      (2,[.6,0,.8,0,1,.7,.4,.6])])

    def test_empty(self):
        rows,table=inputs([(0,[1,0,0,0,0,0,0,0])])
        for mode in access.TASKS:
            p=access.plan(rows,mode)
            self.assertEqual(p["queries"],[])
            out=access.evaluate(rows,mode,p)
            self.assertEqual(out["gain"],0)
            if "corrections" in out:self.assertIsNone(out["corrections"]["contrasts"]["S-J"]["strict"])

    def test_untrusted(self):
        rows,table=inputs([(0,[0,0,0,0,1,1,1,1])])
        orig=access.plan(rows)
        with self.assertRaises(ValueError):access.evaluate(rows,"combined",orig)
        out=access.fill_from_grid(rows,"combined",table)
        for bad in (True,False,-1,2,"nan","1/3",None," 1","١",""):
            x=deepcopy(out)
            x["queries"][0]["grade"]=bad
            with self.assertRaises(ValueError):access.evaluate(rows,"combined",x)
        for count in (0,1,3):
            p=deepcopy(out)
            p["queries"]=(p["queries"]*2)[:count]
            with self.assertRaises(ValueError):access.evaluate(rows,"combined",p)
        for key in ("format","input_sha256","task","records","width"):
            p=deepcopy(out)
            p[key]=False
            with self.assertRaises(ValueError):access.evaluate(rows,"combined",p)
        for name,row in (("different",[0,0,0,0,1,1,1,1]),("0",[0,1,0,0,1,1,1,1])):
            other,new=inputs([(name,row)])
            with self.assertRaises(ValueError):access.fill_from_grid(rows,"combined",new)
            with self.assertRaises(ValueError):access.evaluate(other,"combined",out)
        with self.assertRaises(ValueError):access.fill_from_grid(rows,"combined",table+table)
        with self.assertRaises(ValueError):access.fill_from_grid(rows,"combined",[])
        with self.assertRaises(ValueError):access.evaluate(rows,"singles",out)
        for x in orig["queries"]:x["grade"]=0.3
        revised=anchor.decode_packet(io.StringIO(json.dumps(orig)))
        correct=access.evaluate(rows,"combined",revised)
        self.assertEqual(correct["singles"]["J"],30)
        self.assertEqual(correct["removals"]["J"],70)
        self.assertEqual(correct["fixed_points"],{"QP":-30,"PQ":-70})
        with self.assertRaises(ValueError):anchor.decode_packet(io.StringIO('{"task":"a","task":"b"}'))


if __name__=="__main__":unittest.main()
