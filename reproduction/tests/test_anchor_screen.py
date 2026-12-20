"""Compare sparse lookups with dense threshold passes and verify certificates."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from io import StringIO
from anchor_screen import FIXED,decode_packet,Item,MODES,demand,evaluate,filled,linked,template,unique
from analysis import anchor_profiles as profiles
from onset_example import photos,pages

HERE=Path(__file__).resolve().parents[1]


def row(b=0,o=1,mp=1,cp=0,mq=0,cq=1,uid="test"):
    return Item("g",uid,F(100),8,*map(F,(b,o,mp,cp,mq,cq)))


def binary_or_half(r,mode,answers):
    total={k:F(0) for k in MODES[mode]}
    for mid in (F(1,2),F(1)):
        for label in total:
            b,o=r.b,r.o
            if mode not in FIXED:
                b=max(b,answers["opposite"])
            elif label=="QP":
                o=answers["101"]
            else:
                b=answers["010"]
            m=r.mp if label[0]=="P" else r.mq
            c=r.cp if label[1]=="P" else r.cq
            if b<mid<=o:
                total[label]+=50*(int(m>=mid)-int(c>=mid))
    return total


class Screening(unittest.TestCase):
    def test_all_intersections_and_indispensability(self):
        # Exhaust the two thresholds for all six observed grades.
        for grades in product((0,F(1,2),1),repeat=6):
            r=row(*grades)
            fixed=profiles.fixed((r,))
            for mode in MODES:
                active=demand((r,),mode)
                which=("101","010") if mode in FIXED else ("opposite",)
                candidates={k:set() for k in MODES[mode]}
                for u in which:
                    low={x:0 for x in which}
                    high={**low,u:1}
                    self.assertEqual((r.request,u) in active,
                        binary_or_half(r,mode,low)!=binary_or_half(r,mode,high))
                for response in product((0,F(1,2),1),repeat=len(which)):
                    answers=dict(zip(which,response,strict=True))
                    observed=[]
                    def lookup(uid,key):
                        observed.append((uid,key))
                        return answers[key]
                    got=evaluate((r,),mode,lookup)
                    self.assertEqual(tuple(observed),active)
                    self.assertEqual(len(set(active)),len(active))
                    self.assertEqual(got["points"],binary_or_half(r,mode,answers))
                    if mode in FIXED:
                        retained=100*max(0,min(r.o,answers["101"])-max(r.b,answers["010"]))
                        for k,v in got["points"].items():
                            candidates[k].add(v)
                            a=fixed["profiles"][k]
                            shift=v-a["fixed_input_H"]
                            self.assertLessEqual(shift,fixed["gain"]-retained+a["additional_M"])
                            self.assertGreaterEqual(shift,retained-fixed["gain"]-a["additional_C"])
                if mode in FIXED:
                    for k,v in candidates.items():
                        a=fixed["profiles"][k]
                        self.assertEqual((min(v),max(v)),(a["low"],a["high"]))

    def test_modes_can_require_different_extra_grades(self):
        direct=row(0,1,0,1,1,0)
        unanimous=row(0,1,0,0,1,1)
        for r,left,right in ((direct,1,0),(unanimous,0,1)):
            self.assertEqual(len(demand([r],"reverse-same")),left)
            self.assertEqual(len(demand([r],"reverse-crossed")),right)
            self.assertEqual(len(demand([r],"reverse")),1)

    def test_touch_at_only_an_endpoint_is_empty(self):
        r=row(F(3,4),F(1,4),F(1,4),F(3,4),0,1)
        self.assertEqual(demand([r],"fixed"),())
        self.assertEqual(demand([r],"reverse"),())

    def test_absent_original_gains_do_not_preclude_new_ones(self):
        self.assertEqual(demand([row(0,0,1,0,1,0)],"fixed"),(("test","101"),))
        self.assertEqual(demand([row(1,1,1,0,1,0)],"fixed"),(("test","010"),))

    def test_group_weights_and_decimal_precision(self):
        p=[("a","one",8,0,1,0,1),("a","two",8,0,0,0,1),("b","three",8,0,1,0,1)]
        a=linked(p,p[::-1])
        self.assertEqual([r.weight for r in a],[25,25,50])
        self.assertEqual(template(a,"fixed")["input_sha256"],template(a[::-1],"fixed")["input_sha256"])
        v=evaluate(a,"reverse",lambda *_:"0.999999999999999999")
        self.assertEqual(v["queried"],2)
        self.assertEqual(set(v["points"].values()),{F(75,10**18)})
        self.assertEqual(v["points"]["QP"],v["points"]["PQ"])

    def test_bad_inputs(self):
        p=[("a","id",8,0,1,0,1)]
        for q in ([],p*2,[("b","id",8,0,1,0,1)],[("a","id",7,0,1,0,1)],
                  [("a","missing",8,0,1,0,1)],[("a","id",8,1,1,0,1)],
                  [("a","id",8,0,1,0,0)],[("a","id",8,0,1.1,0,1)]):
            with self.assertRaises(ValueError):linked(p,q)
        with self.assertRaises(ValueError):evaluate([],"unknown",lambda *_:0)
        with self.assertRaises(ValueError):demand([],"unknown")
        for v in (F(11,10),-1,"NaN","inf",True,[]):
            with self.assertRaises(ValueError):evaluate(linked(p,p),"fixed",lambda *_:v)

    def test_manifest_and_tamper_detection(self):
        p=[("g","r",8,0,1,0,1)]
        a=linked(p,p)
        data=template(a,"fixed")
        self.assertEqual(len(data["queries"]),2)
        for q in data["queries"]:q["grade"]="0.25"
        result=filled(a,"fixed",data)
        self.assertEqual(result["points"],{"QP":25,"PQ":75})
        data["queries"].reverse()
        self.assertEqual(filled(a,"fixed",data),result)
        for field,new in (("mode","reverse"),("width",True),("records",True),
                          ("input_sha256","wrong"),("format",None),("queries",{}),
                          ("queries",data["queries"][:1]),("queries",data["queries"]*2)):
            with self.assertRaises(ValueError):filled(a,"fixed",{**data,field:new})
        for field,new in (("request",[]),("read","111"),("read","opposite"),("grade",None),
                          ("grade",False),("grade","NaN"),("grade","0.9/1.0"),("grade",2)):
            bad=deepcopy(data)
            bad["queries"][0][field]=new
            with self.assertRaises(ValueError):filled(a,"fixed",bad)
        with self.assertRaises(ValueError):filled(a,"reverse",data)
        with self.assertRaises(ValueError):unique([("a",1),("a",1)])

    def test_empty_screen(self):
        a=(row(0,0,0,0,0,0),)
        d=template(a,"fixed")
        self.assertEqual(d["queries"],[])
        self.assertEqual(filled(a,"fixed",d)["points"],{"QP":0,"PQ":0})

    def test_request_is_not_a_json_number(self):
        rows=(row(0,1,1,0,1,0,uid="1.0"),)
        packet=template(rows,"fixed")
        for q in packet["queries"]:q["grade"]=1
        raw=json.dumps(packet)
        self.assertEqual(filled(rows,"fixed",decode_packet(StringIO(raw)))["queried"],2)
        for v in ("1.0","1","true","1e0"):
            changed=raw.replace('"1.0"',v)
            with self.assertRaises(ValueError):filled(rows,"fixed",decode_packet(StringIO(changed)))

    def test_strict_decimal_conversion(self):
        rows=(row(0,1,1,0,1,0),)
        for v in ("0_1","_0_.5_","1e-_1"," 1","1 ","0 _","０.７"):
            with self.assertRaises(ValueError):evaluate(rows,"reverse",lambda *_:v)
            p=[("g","id",8,0,v,0,1)]
            with self.assertRaises(ValueError):linked(p,p)
        d=template(rows,"reverse")
        raw=json.dumps(d).replace("null","0.999999999999999999")
        parsed=decode_packet(StringIO(raw))
        self.assertEqual(set(filled(rows,"reverse",parsed)["points"].values()),{F(1,10**16)})

    def test_single_anchors(self):
        rows=(row(0,1,1,0,1,0),)
        combined=evaluate(rows,"fixed",lambda *_:".25")["points"]
        for mode,label in (("fixed-101","QP"),("fixed-010","PQ")):
            d=template(rows,mode)
            self.assertEqual(len(d["queries"]),1)
            self.assertEqual(d["queries"][0]["read"],mode[6:])
            d["queries"][0]["grade"]="25e-2"
            self.assertEqual(filled(rows,mode,d)["points"],{label:combined[label]})

    def test_cli(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            p=path/"P.csv"
            q=path/"Q.csv"
            for f in (p,q):f.write_text("group,request,width,B,M,C,O\ng,r,8,0,1,0,1\n")
            cmd=[sys.executable,"-BS",str(HERE/"anchor_screen.py"),str(p),str(q),"--mode","reverse"]
            d=json.loads(subprocess.check_output(cmd,cwd=tmp))
            self.assertEqual(len(d["queries"]),1)
            file=path/"answers.json"
            file.write_text(json.dumps(d))
            cmd.extend(("--filled",str(file),"--exact"))
            self.assertNotEqual(subprocess.run(cmd,cwd=tmp,capture_output=True).returncode,0)
            d["queries"][0]["grade"]="0.12"
            file.write_text(json.dumps(d))
            y=json.loads(subprocess.check_output(cmd,cwd=tmp))
            self.assertEqual(y["points"],{t:"88" for t in MODES["reverse"]})


class Measurements(unittest.TestCase):
    def test_photo_witnesses(self):
        for label,count,eligible,drop,extra in (("familiar",306,131,12,21),("single",163,87,16,24)):
            readings=linked(*photos(label))
            self.assertEqual(len(demand(readings,"fixed")),count)
            w=profiles.photos_witnesses(readings)
            self.assertEqual(w["ordinary"],eligible)
            self.assertEqual(w["minimum_union"],drop)
            self.assertEqual(w["add_favor_M"]["common"],eligible)
            self.assertEqual(w["add_favor_M"]["modified"],extra)
            self.assertEqual(w["add_tied"]["correct"],w["add_favor_M"]["correct"])
            self.assertEqual(w["drop_favor_M"]["correct"],w["drop_tied"]["correct"])

    def test_document_coverage(self):
        for reader,total in (("7B",485),("Smol",501)):
            r=profiles.fixed(linked(*pages(reader)))
            self.assertEqual(r["required"],total)
            for p in r["profiles"].values():
                self.assertLess(p["sufficient_retention_ratio"],F(52,100))
                self.assertLess(p["low"],0)
                self.assertGreater(p["high"],0)


if __name__=="__main__":
    unittest.main()
