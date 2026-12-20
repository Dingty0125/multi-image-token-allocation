"""Synthetic and exhaustive checks of the paired three-switch estimator."""
import unittest
from copy import deepcopy
from itertools import product
import json
import numpy as np
from analysis import factor as f


def fixture():
    """Every binary response pattern occurs. No model readings or real records."""
    rows=[]
    for i in range(226):
        owners=i%2
        votes=[5 if i<51 else 7,5 if i<8 else 8]
        for d,j in product(range(2),range(4)):
            a=owners^(j//2)^(j%2)^d
            ref=votes[a^d]
            scores=[0.,0.] if i%17==0 else [float(d),float(1-d)]
            slot=int(scores[1]<scores[0] if j%2 else scores[1]>scores[0])
            values=[0]*18
            plan=[[4,14,2,5,7,15,16,8],[4,12,6,3,1,11,10,0]][slot]
            for k,v in zip(plan,f.ALL[len(rows)%256]):values[k]=int(v)
            for k in (0,4,8):values[k+9]=values[k]
            raw=dict(score=values,votes=[x*ref for x in values],length=[2]*18,first=[0]*18,
                     tie=[0]*18,cap=[0]*18)
            rows.append(dict(group=i,display=d,iteration=j,swapped=i%2,annotated=a,preview=scores,slot=slot,
                             consensus=ref,minimum=min(votes),primary=raw,exchange=deepcopy(raw),
                             layout_diff={k:[0]*18 for k in f.paired.LAYOUT}))
    return rows


class FactorTests(unittest.TestCase):
    def test_patterns(self):
        x=np.array(f.ALL)
        g=np.arange(256)//8
        self.assertEqual(f.index(x).tolist(),list(range(256)))
        table=f.census(x,g)
        self.assertEqual(len(table["joint"]),64)
        self.assertEqual({v["count"] for v in table["joint"].values()},{1})
        sums=table["support"]
        for k,n in {"one":56,"two":7,"three":1,"gain":64}.items():self.assertEqual(sums[k]["count"],n)
        for bits in ("100","010","001"):
            for k,n in {"gain_":32,"exclusive_":8,"all_omissions_":4,"loss_":32}.items():
                self.assertEqual(sums[k+bits]["count"],n)
            self.assertTrue(all(sums["cross_"+bits+"_"+z]["count"]==16 for z in ("00","01","10","11")))

    def test_truth_table(self):
        for k,row in enumerate(f.ALL):
            b,s,h,hs,c,cs,ch,o=row
            g=(not b) and o
            scores=f.terms(row)
            for code,success,double in (("001",s,ch),("010",h,cs),("100",c,hs)):
                self.assertEqual(scores["loss_"+code],g and not double)
                self.assertEqual(scores["exclusive_"+code],g and success and (c+h+s)==1)
                self.assertEqual(scores["all_omissions_"+code],
                    g and success and all(not row[j] for j in range(8) if not (int(code,2)&j)))
            self.assertEqual(scores["fixed_QP"],(1-b)*cs*(s-c))
            self.assertEqual(scores["fixed_PQ"],(1-h)*o*(hs-ch))
            self.assertEqual(scores["ordinary_QQ"],g*(s-ch))
            self.assertEqual(scores["ordinary_PP"],g*(hs-c))
            self.assertEqual(scores["gain_101-111_losses"],g*(1-cs))
            self.assertEqual(scores["all_101-111"],cs-o)
            self.assertEqual(scores["100-001"],g*(c-s))

    def test_joint_extrema(self):
        # All 3**8 possible partial assignments, using subsets of the full
        # truth table determined by fixed observed bits alone.
        for state in product([0,1,2],repeat=8):
            fixed=sum((a==1)*(128>>i) for i,a in enumerate(state))
            free=sum((a==2)*(128>>i) for i,a in enumerate(state))
            e=[i for i,t in enumerate(f.ALL) if all(a==2 or a==b for a,b in zip(state,t))]
            x=f.VALUES[e]
            got=f.freedom(fixed,free)
            self.assertEqual(len(e),1<<state.count(2))
            self.assertTrue(np.array_equal(got[0],x.min(axis=0)))
            self.assertTrue(np.array_equal(got[1],x.max(axis=0)))
        row=np.array([[0,1,0,1,1,0,1,1],[0,0,1,0,0,0,0,1]])
        marked=np.zeros_like(row)
        marked[:,[0,7]]=1
        b=f.extremes(row,marked)
        self.assertEqual(b["gain"],[0,2,2])
        self.assertEqual(b["100-010"],[-1,0,1])
        self.assertEqual(b["loss_010"],[0,2,2])

    def test_profile_demand(self):
        y=np.array(f.ALL+f.ALL)
        z=np.repeat([0,1],256)
        p=f.screens(y,z,np.arange(512)//8)
        self.assertEqual(p["membership"]["common"]["total"]["count"],32)
        self.assertEqual(p["membership"]["reverse"]["total"]["count"],64)
        for k,n in (("fixed",256),("reverse",112),("fixed-101",128),("fixed-010",128)):
            self.assertEqual(p["screen"][k]["queried"],n)
        for k in ("PP","QQ","QP","PQ"):
            self.assertEqual(p["dense"]["ordinary"][k]["net"],0)
        one=np.array([[0,1,0,0,0,1,0,1],[1,0,0,1,1,0,0,1]])
        p=f.screens(one,np.array([1,0]),np.arange(2))
        self.assertEqual(p["screen"]["fixed"]["points"],{"QP":dict(num=50,den=1),"PQ":dict(num=50,den=1)})
        self.assertEqual(p["screen"]["reverse"]["points"]["QP"],dict(num=0,den=1))
        self.assertEqual(p["membership"]["PQ"]["added"]["count"],1)

    def test_exact_order(self):
        rng=np.random.default_rng(34)
        y=rng.integers(0,2,size=(120,8))
        g=np.arange(120)//8
        cov=dict(group=g,slot=g*0,actual=g*0+1,polarity=g%2,majority=g>=0)
        out=f.outcome(y,0*y,g%2,cov,draws=2000,order=1900)
        z=[]
        for row in y:
            b,s,h,hs,c,cs,ch,o=row
            z.append([(1-b)*o*u for u in (c-h,s-h,c-s)])
        pair=np.array(z).reshape(15,8,3).sum(axis=1)
        draw=np.random.Generator(np.random.PCG64(261443)).integers(0,15,(2000,15),dtype=np.int64)
        boot=pair[draw].sum(axis=1)
        sd=boot.std(axis=0,ddof=1)
        maximum=np.sort((abs(boot-pair.sum(axis=0))/sd).max(axis=1))[1899]
        for i,k in enumerate(("100-010","001-010","100-001")):
            rec=out["limits"][k]
            self.assertAlmostEqual(rec["low"],100*(pair.sum(axis=0)[i]-maximum*sd[i])/120,12)
            self.assertAlmostEqual(rec["high"],100*(pair.sum(axis=0)[i]+maximum*sd[i])/120,12)
        self.assertAlmostEqual(maximum,out["bootstrap"]["critical"],12)

    def test_decision(self):
        for title,rows in (("ties",[[0,1,0,0,1,1,1,1],[0,0,0,0,0,1,0,1]]),
                           ("winner",[[0,1,0,0,1,1,1,1],[0,0,0,0,1,1,0,1],[0,0,0,0,0,1,0,1]])):
            y=np.repeat(rows,8*12,axis=0)
            g=np.arange(len(y))//8
            cov=dict(group=g,slot=g*0,actual=g*0,polarity=g%2,majority=g>=0)
            out=f.outcome(y,0*y,g*0,cov,draws=1000,order=950)
            decision=f.decide(out)
            self.assertTrue(decision["prefix_last"])
            self.assertTrue(decision["passes_last"])
            self.assertTrue(decision["robust_preservation"])
            self.assertEqual(decision["passes"],["100"] if title=="winner" else [])
            for grade,membership in ((0,False),(1,True)):
                final=f.finish({"primary":out,"exchange":out},{"score":{"all":grade}},membership)
                self.assertFalse(final["supported_prefix_last"])
                self.assertFalse(final["supported_winner"])
            risk=deepcopy(out)
            risk["bounds"]=f.extremes(y,np.ones_like(y))
            final=f.finish({"primary":out,"exchange":risk},{"score":{"all":0}},True)
            self.assertFalse(final["supported_prefix_last"])
            self.assertFalse(final["robust_preservation"])
        y=np.tile([0,0,1,0,0,0,0,1],(16,1))
        g=np.arange(len(y))//8
        cov=dict(group=g,slot=g*0,actual=g*0,polarity=g%2,majority=g>=0)
        out=f.outcome(y,0*y,g*0,cov,draws=80,order=76)
        self.assertTrue(all(x["low"] is None for x in out["limits"].values()))
        self.assertEqual(f.decide(out)["observed"],["010"])
        self.assertEqual(f.decide(out)["passes"],[])
        self.assertFalse(f.decide(out)["preserves"])

    def test_zero_touch_and_reversed_orientation(self):
        y=np.repeat([[0,0,1,1,1,1,1,1],[0,0,1,1,0,1,1,1],[0,0,0,0,0,0,0,1]],96,axis=0)
        g=np.arange(len(y))//8
        cov=dict(group=g,slot=g*0,actual=g*0,polarity=g%2,majority=g>=0)
        out=f.outcome(y,0*y,g*0,cov,draws=1000,order=950)
        self.assertEqual(f.decide(out)["passes"],["010"])
        out["limits"]["100-010"]["high"]=0.
        self.assertEqual(f.decide(out)["passes"],[])
        y=np.zeros_like(y)
        out=f.outcome(y,0*y,g*0,cov,draws=1000,order=950)
        self.assertFalse(f.decide(out)["preserves"])
        self.assertFalse(f.decide(out)["observed"])

    def test_export(self):
        rows=fixture()
        cov,m,drift=f.build(rows)
        x,reverse=f.orient(m["primary"]["score"],cov["slot"])
        self.assertEqual(f.index(x).tolist(),[i%256 for i in range(1808)])
        self.assertFalse(reverse.any())
        self.assertEqual(drift["pred"]["all"],0)
        y=rows[1]["primary"]
        y["tie"][2]=1
        rows[1]["layout_diff"]["tie"][2]=1
        rows[1]["layout_diff"]["gaps"][2]=1
        # The first four prompts contain a detector tie and all choose slot 0.
        out=f.analyze_rows(rows,draws=2000,order=1900)
        self.assertTrue(out["decision"]["grade_agreement"])
        self.assertEqual(out["layouts"]["primary"]["flags"]["count"],1)
        self.assertEqual(out["layouts"]["exchange"]["flags"]["count"],0)
        self.assertEqual(out["difference"]["tie"]["by_cell"]["010"],1)
        self.assertEqual(out["preview"]["majority"]["total"]["pairs"],175)
        self.assertEqual(out["preview"]["all"]["ties"]["count"],112)
        self.assertEqual(len(out["layouts"]["primary"]["patterns"]),256)
        json.dumps(out,allow_nan=False)

    def test_extra_counts_and_fractions(self):
        y=np.array([[0,0,0,0,0,1,0,1]])
        flags=0*y
        flags[0,2]=1
        b=f.extremes(y,flags)
        self.assertEqual(b["joint_000101"],[0,1,1])
        self.assertEqual(b["joint_010101"],[0,0,1])
        self.assertEqual(b["PQ_lost"],[0,0,1])
        self.assertEqual(b["stratum_01_000-010_losses"],[0,0,1])
        self.assertEqual(b["common_kept"],[0,1,1])
        ids=np.array([0,0])
        table=f.census(np.r_[y,0*y],ids)
        self.assertEqual(table["conditional"]["two"],1.)
        self.assertEqual(table["conditional"]["gain_001"],0.)
        self.assertIsNone(f.census(0*y,ids[:1])["conditional"]["gain_001"])
        self.assertTrue(all(v==[0,0,0] for v in f.extremes(y[:0],flags[:0]).values()))

    def test_unrelated_disagreement(self):
        rows=fixture()
        for r in rows:
            values=[int(j not in (4,13)) for j in range(18)]
            for branch in ("primary","exchange"):
                r[branch].update(score=values.copy(),votes=[v*r["consensus"] for v in values])
        for field in ("score","votes"):rows[0]["exchange"][field][1]=0
        for field in ("score","tokens","pred"):rows[0]["layout_diff"][field][1]=1
        result=f.analyze_rows(rows,draws=40,order=38)
        d=result["decision"]
        self.assertFalse(d["grade_agreement"])
        self.assertTrue(d["membership_agreement"])
        self.assertTrue(d["robust_preservation"])
        self.assertFalse(d["supported_winner"])
        for v in result["layouts"].values():
            self.assertEqual(v["bounds"]["gain"],[1808]*3)
            self.assertEqual(v["bounds"]["loss_010"],[0]*3)

    def test_reject_corrupt(self):
        for edit in (lambda a:a.update(slot=1),lambda a:a.update(annotated=1),
                     lambda a:a.update(consensus=6),lambda a:a.update(preview=[1.,0.]),
                     lambda a:a["exchange"]["score"].__setitem__(2,1),
                     lambda a:a["layout_diff"]["tokens"].__setitem__(9,1),
                     lambda a:a["exchange"]["length"].__setitem__(11,1),
                     lambda a:a["primary"]["cap"].__setitem__(1,1),
                     lambda a:a["primary"]["votes"].__setitem__(1,8)):
            rows=fixture()
            edit(rows[0])
            with self.assertRaises(AssertionError):f.build(rows)


if __name__=="__main__":unittest.main()
