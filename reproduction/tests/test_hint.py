"""Synthetic exports and independent enumeration for the shared-word comparison."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
import math
import unittest

import numpy as np

from analysis import hint as h


POSITIONS=((4,14,2,5,7,15,16,8),(4,12,6,3,1,11,10,0))
DIFF=("pred","generated","capped","margin","first","score","tokens","gaps","tie","first_logits")
EXPECTED=("B_A-B_N","OB_A-OB_N","P_N","Q_N","D_N","P_A","Q_A","D_A","I","I_absence-I_presence")


def pattern(request,word):
    return [int(v) for v in format((157*request+37*word)%256,"08b")]


def fixture():
    rows=[]
    for i,d,p in product(range(174),range(2),range(2)):
        owner=(i//2)%2
        truth=owner^d^p
        votes=[5 if i<22 else 6+i%5,6+(i+1)%5]
        consensus=votes[truth^d]
        preview=[0.,0.] if i%13==0 else [float(d),float(1-d)]
        slot=int(preview[1]<preview[0] if p else preview[1]>preview[0])
        for w in range(4):
            values=[0]*18
            for k,v in zip(POSITIONS[slot],pattern(4*i+2*d+p,w),strict=True):values[k]=v
            for k in (0,4,8):values[k+9]=values[k]
            raw=dict(score=values,votes=[consensus*x for x in values],length=[2]*18,
                     cap=[0]*18,tie=[0]*18,first=[0]*18)
            rows.append(dict(group=i,display=d,iteration=p,word=w,slot=slot,swapped=i%2,
                annotated=truth,minimum=min(votes),consensus=consensus,preview=preview.copy(),
                primary=raw,exchange=deepcopy(raw),layout_diff={k:[0]*18 for k in DIFF}))
    return dict(name="hteval7",panel="hint",blocks=174,exchange="all",examples=rows)


def manual(row):
    b,s,h,hs,k,ks,kh,o=row
    g=int(o>b)
    p=hs-k if g else 0
    q=s-kh if g else 0
    return b,o-b,p,q,q-p,g


def full_terms(n,a,polarity):
    b,w,p,q,d,g=manual(n)
    bb,ww,pp,qq,dd,gg=manual(a)
    return [bb-b,ww-w,p,q,d,pp,qq,dd,dd-d,(2 if polarity else -2)*(dd-d),g,gg]


def completions(row,mask):
    return product(*[(0,1) if free else (value,) for value,free in zip(row,mask,strict=True)])


class HintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=fixture()

    def test_routing_and_slices(self):
        rows=self.data["examples"]
        cov,runs,diff=h.build(rows)
        y,marked,flags=h.selected(runs["primary"],cov)
        right=[]
        for j,r in enumerate(rows[::4]):
            slot=r["slot"]
            right.append(slot==r["annotated"])
            self.assertEqual(int(cov["slot"][j]),slot)
            for k,w in (("U",0),("N",1),("A",2+slot),("X",3-slot)):
                self.assertEqual(y[k][j].tolist(),pattern(j,w))
                self.assertFalse(marked[k][j].any())
        self.assertEqual(diff["score"]["all"],0)
        self.assertFalse(any(v["count"] for v in flags.values()))
        sets=h.subsets(cov)
        self.assertEqual(sets["correct_choice"].tolist(),right)
        self.assertEqual(int(sets["ties"].sum()),14*4)
        self.assertFalse(cov["slot"][sets["ties"]].any())
        self.assertEqual(np.flatnonzero(sets["majority"]).tolist(),list(range(88,696)))
        for k,c in (("presence","absence"),("display0","display1"),("correct_choice","wrong_choice"),
                    ("majority","five_vote")):
            self.assertTrue(np.array_equal(sets[k],~sets[c]))
        for key,mask in sets.items():
            out=h.breakdown(y,cov["group"],mask)
            self.assertEqual(out["requests"],int(mask.sum()))
            transitions=[[0]*4 for _ in range(4)]
            for n,a in zip(y["N"][mask],y["A"][mask],strict=True):
                transitions[2*n[0]+n[7]][2*a[0]+a[7]]+=1
            self.assertEqual(out["turnover"]["N_to_A"],transitions)
            for k in "UNAX":
                z=y[k][mask]
                g=z[(z[:,0]==0)&(z[:,7]==1)]
                self.assertEqual(out["texts"][k]["gain"]["count"],len(g))
                for label,v in (("overall",z),("on_gains",g)):
                    self.assertEqual(list(out["texts"][k][label]["success"].values()),v.sum(axis=0).tolist())
            a,x,n=(y[k][mask,0] for k in "AXN")
            self.assertEqual(out["B"]["A-X"]["net"],int(a.sum()-x.sum()))
            self.assertEqual(out["B"]["half_sum-N"]["net"],(int(a.sum()+x.sum())/2-int(n.sum())))

    def test_all_single_text_states(self):
        # The sum of completion counts over these 3**8 states is 4**8.
        for state in product((0,1,-1),repeat=8):
            fixed=sum((v==1)*(128>>i) for i,v in enumerate(state))
            free=sum((v==-1)*(128>>i) for i,v in enumerate(state))
            values=np.array([manual(row) for row in completions(state,[z==-1 for z in state])])
            lo,hi=h.freedom(fixed,free)
            self.assertEqual(lo.tolist(),values.min(axis=0).tolist())
            self.assertEqual(hi.tolist(),values.max(axis=0).tolist())
        with self.assertRaises(AssertionError):h.freedom(8,8)

    def test_full_cartesian_regrading(self):
        # No factorization in this oracle. It includes 65,536 completions on each of two rows.
        rng=np.random.default_rng(481)
        n,a=rng.integers(0,2,size=(2,40,8))
        mn,ma=rng.integers(0,4,size=(2,40,8))==0
        mn[:2]=ma[:2]=True
        mn[2]=ma[2]=False
        # One free O can add or remove both profile nets, but their difference stays zero.
        n[2]=[0,1,0,1,0,0,0,1]
        mn[2,7]=True
        p=np.arange(len(n))%2
        observed,bounds=h.extremes(n,a,mn,ma,p)
        expected=np.zeros((3,12),dtype=int)
        for i in range(len(n)):
            left=completions(n[i].tolist(),mn[i])
            right=completions(a[i].tolist(),ma[i])
            table=np.array([full_terms(u,v,int(p[i])) for u,v in product(left,right)])
            actual=full_terms(n[i].tolist(),a[i].tolist(),int(p[i]))
            self.assertEqual(observed[i].tolist(),actual[:10])
            if i==2:self.assertEqual(set(table[:,4]),{0})
            expected+=np.array([table.min(axis=0),actual,table.max(axis=0)])
        self.assertEqual(list(bounds),[*EXPECTED,"gain_N","gain_A"])
        self.assertEqual(list(bounds.values()),expected.T.tolist())

    def test_rank_and_shared_pair_draws(self):
        rng=np.random.default_rng(291)
        n,a=rng.integers(0,2,size=(2,148,8))
        polarity=np.arange(len(n))%2
        x,b=h.extremes(n,a,n*0,a*0,polarity)
        self.assertTrue(all(lo==z==hi for lo,z,hi in b.values()))
        draws,order=1051,999
        out,meta=h.simultaneous(x.reshape(37,4,10).sum(axis=1),draws,order)
        raw=[full_terms(v.tolist(),w.tolist(),i%2)[:10] for i,(v,w) in enumerate(zip(n,a,strict=True))]
        pair=np.array(raw).reshape(37,4,10).sum(axis=1)
        ids=np.random.Generator(np.random.PCG64(261456)).integers(0,37,(draws,37),dtype=np.int64)
        samples=pair[ids].sum(axis=1)
        dev=samples-pair.sum(axis=0)
        variance=[Fraction(sum(q*q for q in col),draws-1)-Fraction(sum(col)**2,draws*(draws-1))
                  for col in samples.T.tolist()]
        maxima=[max(v*v/s for v,s in zip(row,variance,strict=True)) for row in dev.tolist()]
        rank=math.sqrt(sorted(maxima)[order-1])
        self.assertAlmostEqual(meta["critical"],rank,14)
        self.assertEqual(meta["calibrated"],10)
        for i,key in enumerate(EXPECTED):
            center=100*sum(row[i] for row in raw)/148
            se=100*math.sqrt(variance[i])/148
            self.assertEqual(out[key]["value"],center)
            self.assertAlmostEqual(out[key]["se"],se,13)
            self.assertAlmostEqual(out[key]["low"],center-rank*se,12)
            self.assertAlmostEqual(out[key]["high"],center+rank*se,12)

    def test_constant_and_exact_zero(self):
        pair=np.zeros((174,10),dtype=np.int64)
        pair[:,3]=1
        flat,meta=h.simultaneous(pair,100,95)
        self.assertIsNone(meta["critical"])
        self.assertTrue(all(v["high"] is v["low"] is v["se"] is None for v in flat.values()))
        self.assertEqual(flat["Q_N"]["value"],25.)
        pair[:4,0]=1
        pair[:4,1]=-1
        out,meta=h.simultaneous(pair)
        self.assertEqual(meta["calibrated"],2)
        self.assertEqual(out["B_A-B_N"]["low"],0.)
        self.assertEqual(out["OB_A-OB_N"]["high"],0.)
        self.assertIsNone(out["Q_N"]["low"])

    def test_turnover(self):
        n,a=[],[]
        for i,j in product(range(4),repeat=2):
            n.append([i//2,1,0,0,1,0,0,i%2])  # u=2
            a.append([j//2,0,0,1,0,0,1,j%2])  # u=-2
        out=h.turnover(np.array(n),np.array(a),np.arange(16)//4)
        self.assertEqual(out["order"],["00","01","10","11"])
        self.assertEqual(out["N_to_A"],[[1]*4]*4)
        self.assertEqual(out["I"]["net"],-16)
        self.assertEqual(out["I"]["points"],-100.)
        for k,count,pairs,net in (("retained",1,1,-4),("arrivals",3,3,-6),
                                  ("departures",3,1,-6),("neither",9,3,0)):
            z=out["parts"][k]
            self.assertEqual([z["count"],z["pairs"],z["net"],z["mean"]],[count,pairs,net,net/count])
            self.assertEqual(z["points"],100*net/16)
        self.assertEqual(out["parts"]["departures"]["N"]["D"]["mean"],2)
        self.assertIsNone(out["parts"]["departures"]["A"]["D"]["mean"])
        z=np.zeros((4,8),dtype=int)
        same=h.turnover(z,z,np.zeros(4,dtype=int))
        self.assertIsNone(same["parts"]["retained"]["mean"])
        stats=h.describe(z,np.zeros(4,dtype=int))["on_gains"]
        self.assertTrue(all(v is None for v in stats["fractions"].values()))
        self.assertTrue(all(v["mean"] is None for v in stats["contrasts"].values()))

    def test_profiles_and_removals(self):
        rows=np.array(list(product((0,1),repeat=8)))
        # Asymmetric repeats give nonzero margins even in crossed and isolated rows.
        rows=np.vstack((rows,[[0,1,0,0,1,0,1,1]]*7,[[0,1,1,1,0,1,0,1]]*4,
                        [[1,1,0,1,0,1,1,0]]*3,[[0,0,1,1,0,1,1,0]]*2))
        out=h.describe(rows,np.arange(len(rows))//4)
        self.assertEqual(out["gain"]["count"],75)
        self.assertEqual(out["loss"]["count"],67)
        for key,y in (("overall",rows),("on_gains",rows[rows[:,7]>rows[:,0]])):
            for label,i,j in (("PP",3,4),("QQ",1,6),("QP",1,4),("PQ",3,6),("100-010",4,2),
                              ("001-010",1,2),("100-001",4,1),("101-111",5,7)):
                got=out[key]["contrasts"][label]
                self.assertEqual(got["wins"],sum(v[i]>v[j] for v in y))
                self.assertEqual(got["losses"],sum(v[i]<v[j] for v in y))
                net=int(y[:,i].sum()-y[:,j].sum())
                self.assertEqual(got["mean"],net/len(y))
                self.assertEqual(got["points"],100*net/len(rows))
            for label,i in (("001",6),("010",5),("100",3)):
                self.assertEqual(out[key]["removal_losses"][label]["count"],sum(v[i]<v[7] for v in y))

    def test_full_report(self):
        data=self.data.copy()
        rows=data["examples"]=self.data["examples"].copy()
        rows[:4]=deepcopy(rows[:4])
        # At a preview tie the first ordinal is A. A's primary O ends tied without a stop.
        for j in (8,17):
            for k,v in (("tie",1),("length",24),("cap",1)):rows[2]["primary"][k][j]=v
            for k in ("generated","capped","tokens","tie","gaps"):rows[2]["layout_diff"][k][j]=1
        # N stops on decision 24 in both layouts. An exchange-only late tie is still free.
        for mode in ("primary","exchange"):rows[1][mode]["length"][14]=24
        rows[1]["exchange"]["tie"][14]=1
        for k in ("tie","gaps"):rows[1]["layout_diff"][k][14]=1
        # A first-step tie in the other word must never be routed into A.
        for mode in ("primary","exchange"):
            for k in ("first","tie"):rows[3][mode][k][2]=1
            # Five minority votes can tie the designated answer without earning its binary grade.
            rows[0][mode]["votes"][14]=5
        out=h.report(data)
        json.dumps(out,sort_keys=True,allow_nan=False)
        self.assertEqual([out[k] for k in ("pairs","requests","continuations","physical")],[174,696,2784,100224])
        self.assertEqual(out["family"],list(EXPECTED))
        self.assertEqual(out["preview"]["all"]["ties"]["count"],56)
        self.assertEqual(out["preview_displays"],dict(total=348,ties=28))
        self.assertEqual(out["preview"]["majority"]["total"],dict(count=608,pairs=152))
        self.assertTrue(out["decision"]["grade_agreement"])
        self.assertTrue(out["decision"]["membership_agreement"])
        self.assertEqual(out["difference"]["tie"]["all"],3)
        self.assertEqual(out["difference"]["tie"]["selected"],2)
        self.assertEqual(out["difference"]["tie"]["requests"],1)
        self.assertEqual(out["difference"]["tie"]["by_text"]["A"],dict(all=2,selected=1))
        m,e=out["layouts"]["primary"],out["layouts"]["exchange"]
        self.assertEqual(m["flags"]["A"]["count"],1)
        self.assertEqual(e["flags"]["A"]["count"],0)
        self.assertEqual(m["flags"]["N"]["count"],0)
        self.assertEqual(m["flags"]["N"]["by_cell"]["stopped_at_cap"]["001"],1)
        self.assertEqual(e["flags"]["N"]["count"],1)
        self.assertEqual(m["flags"]["X"]["count"],1)
        self.assertNotEqual(m["bounds"],e["bounds"])
        self.assertEqual(m["limits"],e["limits"])
        self.assertEqual(m["bootstrap"],dict(seed=261456,draws=100000,order=95000,pairs=[174],
            contrasts=10,calibrated=10,critical=m["bootstrap"]["critical"]))
        contributions=[]
        for i,r in enumerate(rows[::4]):
            n,a=(pattern(i,w) for w in (1,2+r["slot"]))
            contributions.append(full_terms(n,a,i%2))
        for j,k in enumerate((*EXPECTED,"gain_N","gain_A")):
            total=sum(z[j] for z in contributions)
            self.assertEqual(m["bounds"][k][1],total)
            if j<10:self.assertEqual(m["limits"][k]["value"],100*total/696)
        for j,k in enumerate(("presence","absence")):
            self.assertEqual(m["polarity"][k]["points"],100*sum(z[8] for z in contributions[j::2])/348)

    def test_exchange_only_unstopped_caps(self):
        rows=deepcopy(self.data["examples"])
        # Two thirds of pairs have a reversal on all four N requests and just the two A
        # presences. The other pairs have no gains and remain in the common denominator.
        for r in rows:
            actual=r["word"]==2+r["slot"]
            if not (actual or r["word"]==1):continue
            active=r["group"]%3!=2
            v=[0,1,0,0,1,0,0,1] if active else [0]*8
            if active and actual and r["iteration"]:v[0]=1
            z=[0]*18
            for i,t in zip(POSITIONS[r["slot"]],v,strict=True):z[i]=t
            for i in (0,4,8):z[i+9]=z[i]
            for mode in ("primary","exchange"):
                r[mode].update(score=z.copy(),votes=[t*r["consensus"] for t in z])
        clean=h.analyze_rows(rows,1000,950)
        self.assertTrue(all(clean["decision"][k] for k in ("both","shared_reversal","persistence",
                                                            "attenuation","more_negative_absence")))
        v=clean["layouts"]["primary"]["limits"]
        self.assertEqual([v[k]["value"] for k in EXPECTED],
                         [100*z/696 for z in (232,-232,-464,464,928,-232,232,464,-464,-928)])
        for r in rows:
            if r["word"]!=2+r["slot"] or r["iteration"] or r["group"]%3==2:continue
            o=POSITIONS[r["slot"]][7]
            for i in (o,o+9):
                r["exchange"]["length"][i]=24
                r["exchange"]["cap"][i]=1
                for k in ("generated","capped","tokens","gaps"):r["layout_diff"][k][i]=1
        flagged=h.analyze_rows(rows,1000,950)
        m,e=flagged["layouts"].values()
        self.assertEqual(m["bounds"]["gain_A"],[232]*3)
        self.assertEqual(e["bounds"]["gain_A"],[0,232,232])
        self.assertEqual(e["bounds"]["D_A"],[0,464,464])
        self.assertEqual(m["limits"],e["limits"])
        self.assertEqual(e["flags"]["A"]["count"],232)
        self.assertEqual(flagged["difference"]["marked"]["all"],464)
        d=flagged["decision"]
        self.assertTrue(d["smaller_shift"] and d["reversal"]["N"] and d["both"])
        self.assertFalse(d["attenuation"] or d["persistence"] or d["shared_reversal"])

    def test_disagreement_blocks_both_layouts(self):
        rows=self.data["examples"].copy()
        rows[0]=deepcopy(rows[0])
        # U and a direction never selected. Even this change fails complete grade agreement.
        for j in (0,9):
            rows[0]["exchange"]["score"][j]=1
            rows[0]["exchange"]["votes"][j]=rows[0]["consensus"]
            for k in ("pred","tokens","score"):rows[0]["layout_diff"][k][j]=1
        out=h.analyze_rows(rows,100,95)
        self.assertEqual(out["difference"]["score"]["selected"],0)
        self.assertEqual(out["difference"]["votes"]["all"],2)
        self.assertEqual(out["difference"]["membership"]["all"],1)
        self.assertEqual(out["difference"]["membership"]["selected"],0)
        self.assertFalse(out["decision"]["grade_agreement"])
        self.assertFalse(out["decision"]["membership_agreement"])
        self.assertEqual(set(out["decision"]["supported_signs"].values()),{0})

    def test_strict_decisions(self):
        def run():
            sign=(1,-1,-1,1,1,-1,1,1,-1,-1)
            limits={k:dict(low=x-.5,high=x+.5) for k,x in zip(EXPECTED,sign,strict=True)}
            bounds={k:[2*x-1,2*x,2*x+1] for k,x in zip(EXPECTED,sign,strict=True)}
            bounds.update(gain_A=[1,2,3],gain_N=[1,2,3])
            return dict(bounds=bounds,limits=limits)
        def finish(x,grade=0,gain=0):
            return h.finish(dict(primary=run(),exchange=x),dict(score=dict(all=grade),membership=dict(all=gain)))
        ok=finish(run())
        keys=("helps_B","shrinks_advantage","both","shared_reversal","persistence",
              "smaller_shift","attenuation","more_negative_absence")
        self.assertTrue(all(ok[k] for k in keys))
        for grade,gain in ((1,0),(0,1)):self.assertFalse(any(finish(run(),grade,gain)[k] for k in keys))
        for k in EXPECTED:
            for bad in (None,0.):
                x=run()
                x["limits"][k]["low" if x["bounds"][k][1]>0 else "high"]=bad
                self.assertEqual(finish(x)["supported_signs"][k],0)
            x=run()
            x["bounds"][k][0 if x["bounds"][k][1]>0 else 2]=0
            self.assertEqual(finish(x)["supported_signs"][k],0)
        x=run()
        x["bounds"]["gain_A"][0]=0
        self.assertFalse(finish(x)["persistence"])
        self.assertTrue(finish(x)["reversal"]["N"])
        x=run()
        x["limits"]["D_N"]["low"]=0.
        d=finish(x)
        self.assertTrue(d["smaller_shift"] and d["persistence"])
        self.assertFalse(d["attenuation"] or d["shared_reversal"])
        x=run()
        x["limits"]["B_A-B_N"]["low"]=0.
        d=finish(x)
        self.assertTrue(d["shrinks_advantage"])
        self.assertFalse(d["helps_B"] or d["both"])
        x=run()
        x["limits"]["I"]=dict(low=.1,high=.3)
        x["bounds"]["I"]=[1,2,3]
        self.assertEqual(finish(x)["supported_signs"]["I"],0)
        d=h.finish(dict(primary=x,exchange=x),dict(score=dict(all=0),membership=dict(all=0)))
        self.assertEqual(d["supported_signs"]["I"],1)
        self.assertFalse(d["attenuation"])

    def test_reject_corrupt(self):
        for edit in (dict(name="fxtext7"),dict(panel="text"),dict(blocks=174.),dict(extra=0),
                     dict(exchange="subset"),dict(examples=self.data["examples"][:-1])):
            with self.assertRaises(AssertionError):h.report({**self.data,**edit})
        edits=[
            lambda r:r.update(group=1),lambda r:r.update(display=1),lambda r:r.update(iteration=1),
            lambda r:r.update(word=1),lambda r:r.update(word=False),lambda r:r.update(slot=1),
            lambda r:r.update(annotated=1),lambda r:r.update(swapped=1),lambda r:r.update(minimum=6),
            lambda r:r.update(consensus=6),lambda r:r.update(preview=[1.,0.]),
            lambda r:r.update(preview=[0.,float("nan")]),lambda r:r.update(extra=0),
            lambda r:r["primary"]["tie"].__setitem__(2,True),lambda r:r["primary"]["length"].pop(),
            lambda r:r["primary"]["votes"].__setitem__(2,6),lambda r:r["primary"]["cap"].__setitem__(2,1),
            lambda r:r["exchange"]["first"].__setitem__(2,1),lambda r:r["exchange"]["length"].__setitem__(9,3),
            lambda r:r["layout_diff"]["score"].__setitem__(2,1),lambda r:r["layout_diff"]["tokens"].__setitem__(9,1),
            lambda r:r["layout_diff"]["pred"].__setitem__(2,1),lambda r:r["layout_diff"].pop("gaps"),
            lambda r:[r["layout_diff"][k].__setitem__(2,1) for k in ("margin","first_logits")]]
        for i,edit in enumerate(edits):
            rows=self.data["examples"].copy()
            rows[0]=deepcopy(rows[0])
            edit(rows[0])
            with self.subTest(i=i),self.assertRaises(AssertionError):h.build(rows)
        for key in ("swapped","minimum"):
            rows=self.data["examples"].copy()
            rows[:16]=deepcopy(rows[:16])
            for r in rows[:16]:
                if key=="swapped":r[key]=1
                else:
                    r["minimum"]=6
                    r["consensus"]=6
                    for mode in ("primary","exchange"):r[mode]["votes"]=[6*v for v in r[mode]["score"]]
            with self.subTest(key=key),self.assertRaises(AssertionError):h.build(rows)


if __name__=="__main__":unittest.main()
