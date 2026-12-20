"""Matched suffix effects and empirical checks. Synthetic examples only."""
from itertools import product
from collections import Counter
from math import comb
from unittest import TestCase
from analysis import matched_s as a


class CheckMatched(TestCase):
    def test_projection(self):
        def request(scores,step):
            item=dict(slot=0,iteration=step,preview=scores,consensus=6,minimum=5)
            mat=dict(votes=[0]*18,score=[0]*18,length=[2]*18,cap=[0]*18,tie=[0]*18,first=[0]*18)
            item['primary']=mat
            return item
        for step,scores,slot in ((0,[1,0],0),(1,[1,0],1),(0,[0,1],1),(1,[0,1],0),(1,[0,0],0),(0,[1,1],0)):
            for j,idx in enumerate(a.INDEX[slot]):
                entry=request(scores,step)
                entry["slot"]=slot
                p=entry["primary"]
                for i in [idx]+([idx+9] if idx in (0,4,8) else []):
                    p["score"][i]=p["tie"][i]=1
                    p["votes"][i]=6
                y,f=a.projection(entry)
                self.assertEqual(y,f)
                self.assertEqual(y,tuple(int(i==j) for i in range(8)))
                entry["slot"]=1-slot
                with self.assertRaises(AssertionError):a.projection(entry)

    def test_all_patterns(self):
        for y in product(range(2),repeat=8):
            b,u,k,c,r,x,o,z=y
            obs=a.contrasts(y)
            for m,include in (("gain",b<o),("both_wrong",not (b or o)),
                              ("errors",not b),("all",True),("correct",b)):
                self.assertEqual(obs["sites252",m],(r-u)*include)
                self.assertEqual(obs["sites288",m],(x-k)*include)
                self.assertEqual(obs["change",m],((x-r)-(k-u))*include)
                self.assertEqual(obs["suffix",m],(x-r)*include)
        v=a.limits((0,)*8,(1,)*8)
        self.assertEqual(v["change","gain"],(0,-2,2))

    def test_shared_flags(self):
        # B can change membership. Both matched site comparisons must
        # change eligibility together. Independent intervals are too wide.
        y=(0,0,0,0,1,1,1,1)
        f=(1,0,0,0,0,0,0,0)
        v=a.limits(y,f)
        self.assertEqual(v["sites252","gain"],(1,0,1))
        self.assertEqual(v["sites288","gain"],(1,0,1))
        self.assertEqual(v["change","gain"],(0,0,0))
        f=(0,0,0,0,0,0,1,0)
        v=a.limits(y,f)
        self.assertEqual(v["sites288","gain"],(1,0,1))
        self.assertEqual(v["sites288","both_wrong"],(0,0,1))
        self.assertEqual(v["sites288","errors"],(1,1,1))

    def test_hindsight(self):
        for yb,yo,yx in product((0,1),repeat=3):
            u=[0]*13
            v=[0]*13
            u[a.base.B],u[a.base.O]=yb,yo
            v[a.base.B]=v[a.base.O]=v[0]=1
            row=a.Row("two",0,0,(yb,0,0,0,0,yx,yo,0),(1,0,0,0,0,1,1,0))
            diag=a.hindsight([row],[(tuple(u),tuple(v))])
            self.assertEqual(diag["correct"]["high"],0)
            self.assertEqual(diag["gain"]["high"],1)
            self.assertEqual(diag["gain"]["low"],-1)
            self.assertEqual(diag["all"]["net"],yx-yb)

    def test_hindsight_requires_complete_link(self):
        import json,tempfile
        from pathlib import Path
        clean={k:0 for k in ("different_scores","different_slot","selected_grades","selected_marks",
                             "different_gains","rows_score","rows_votes","rows_length","rows_cap",
                             "rows_first","rows_tie")}
        counts={}
        for name in a.TAGS:
            n,m=a.base.prior.SIZES[name]
            r=counts[name]=dict(images=2*n,displays=2*n,previews=n*m//2,requests=n*m,
                                rows=12*n*m,layout_rows=24*n,selected_rows=5*n*m)
            for key in ("eligibility","scores","selected","signal","slot"):
                r["changed_"+key]=0
            for key in ("pred","tokens","gaps","margin","generated","capped","first_logits","tie","grade"):
                r[key]=r["selected_"+key]=0
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            self.assertNotEqual(a.link_status(root,clean),"matched")
            file=root/"matched_s/links.json"
            file.parent.mkdir()
            for raw in ('{"eight": {}}','{}','{"menu":null}','{"menu":[]}',"[]","{"):
                file.write_text(raw)
                self.assertNotEqual(a.link_status(root,clean),"matched")
            from unittest.mock import patch
            with patch.object(Path,"read_bytes",side_effect=PermissionError):
                self.assertEqual(a.link_status(root,clean),"unreadable raw comparison file")
            data=json.dumps({"menu":counts})
            duplicate=data.replace('"tokens": 0','"tokens": 1, "tokens": 0',1)
            self.assertNotEqual(data,duplicate)
            file.write_text(duplicate)
            self.assertEqual(a.link_status(root,clean),"unreadable raw comparison file")
            file.write_text('{"menu":null,'+data[1:])
            self.assertEqual(a.link_status(root,clean),"unreadable raw comparison file")
            file.write_text(data)
            self.assertEqual(a.link_status(root,clean),"matched")
            self.assertNotEqual(a.link_status(root,{}),"matched")
            for key in ("rows_length","rows_votes","rows_first","rows_score","rows_cap","rows_tie"):
                self.assertNotEqual(a.link_status(root,{**clean,key:2}),"matched")
            import gzip
            ref=dict(preview=[1,0],slot=0,iteration=0,annotated=0,consensus=6,minimum=5)
            ref["primary"]=dict(votes=[0]*18,score=[0]*18,length=[2]*18,cap=[0]*18,first=[0]*18,tie=[0]*18)
            old=dict(examples=[ref])
            data=dict(name="mseval7",panel="menu",blocks=693,exchange="dev",examples=[ref]*4220)
            (root/"mass11").mkdir()
            with gzip.open(root/"mass11/sweval7.json.gz","wt") as f:
                json.dump(dict(examples=old["examples"]*4220),f)
            from copy import deepcopy
            changed=deepcopy(ref)
            changed["primary"]["length"][4]=changed["primary"]["length"][13]=3
            data["examples"][0]=changed
            with gzip.open(root/"matched_s/mseval7.json.gz","wt") as f:json.dump(data,f)
            previous=a.base.Row("single",0,0,0,0,0,0,(0,)*13,(0,)*13)
            with patch.object(a.base,"rows",return_value=[previous]*4220):
                _,_,deviations=a.records(root)
            self.assertEqual(deviations,{**clean,"rows_length":2})
            self.assertNotEqual(a.link_status(root,deviations),"matched")
            counts["U"]["tokens"]=1
            file.write_text(json.dumps({"menu":counts}))
            self.assertNotEqual(a.link_status(root,clean),"matched")
            del counts["U"]["tokens"]
            file.write_text(json.dumps({"menu":counts}))
            self.assertNotEqual(a.link_status(root,clean),"matched")

    def test_empirical_law(self):
        hist=[Counter({-1:2,2:3}),Counter({0:3,1:2}),Counter({1:2})]
        freq=Counter()
        for i,j in product(range(6),repeat=2):
            value=3*i-5+j+2
            freq[value]+=comb(5,i)*3**i*2**(5-i)*comb(5,j)*2**j*3**(5-j)*4
        self.assertEqual(sum(freq.values()),5**10*4)
        self.assertEqual(dict(a.law(hist)),{i:freq[i] for i in range(min(freq),max(freq)+1)})
        obs=8
        test=a.simultaneous(hist,(obs,obs,obs))
        d=test["radius"]
        self.assertEqual(test["below"],sum(n for k,n in freq.items() if abs(k-obs)<d))
        self.assertEqual(test["through"],sum(n for k,n in freq.items() if abs(k-obs)<=d))
        self.assertTrue(320*test["below"]<319*test["total"]<=320*test["through"])
        sharp=a.simultaneous([Counter({2:4})],(8,0,9))
        self.assertEqual((sharp["sign"],sharp["radius"]),(0,0))
