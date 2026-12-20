"""Three-factor text-matched census. No access to source photos or answer strings."""
import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from analysis import photo_match as paired
from anchor_screen import Item, demand, evaluate, MODES, FIXED

ROOT=Path(__file__).resolve().parents[1]/"data"
N=226
R=N*8
SEED=261443
DRAWS=100000
RANK=95000
LABELS=tuple(format(k,"03b") for k in range(8))
SINGLES=(4,2,1)
DOUBLES=(3,5,6)
COMP=((4,2),(1,2),(4,1))
PREFIX=((0,2),(1,3),(4,6),(5,7))
PROFILES={"PP":(3,4),"QQ":(1,6),"QP":(1,4),"PQ":(3,6)}
SLOTS=np.array([[4,14,2,5,7,15,16,8],[4,12,6,3,1,11,10,0]],dtype=np.int64)
ALL=tuple(product((0,1),repeat=8))


def pairname(a,b):return LABELS[a]+"-"+LABELS[b]


def orient(x,slot):
    assert x.ndim==2 and x.shape==(len(slot),18) and paired.binary(slot)
    assert np.array_equal(x[:,0:9:4],x[:,9::4])
    selected=np.take_along_axis(x,SLOTS[slot],axis=1)
    opposite=np.take_along_axis(x,SLOTS[1-slot,7,None],axis=1)[:,0]
    return selected,opposite


def build(rows):
    """Verify order, fresh decisions, annotation symmetry and common duplicate rows."""
    n=len(rows)
    assert n==R
    fields={"group","display","iteration","slot","swapped","preview","annotated","minimum",
            "consensus","primary","exchange","layout_diff"}
    assert all(set(row)==fields for row in rows)
    def col(k):return np.asarray([r[k] for r in rows])
    g,d,j=map(col,("group","display","iteration"))
    assert g.dtype.kind in "iu" and j.dtype.kind in "iu" and paired.binary(d)
    assert np.array_equal(g,np.repeat(np.arange(N),8))
    assert np.array_equal(d,np.tile(np.repeat([0,1],4),N))
    assert np.array_equal(j,np.tile(np.arange(4),2*N))
    slot,truth,swap=map(col,("slot","annotated","swapped"))
    assert all(paired.binary(x) for x in (slot,truth,swap))
    assert swap.sum()==R//2 and np.array_equal(swap,swap[::8][g])
    owner=truth^d^(j%2)
    assert np.array_equal(owner,owner[::8][g]^(j//2))
    preview=col("preview")
    assert preview.shape==(n,2) and preview.dtype.kind in "fiu" and np.isfinite(preview).all()
    assert np.array_equal(preview[::2],preview[1::2])
    assert np.array_equal(slot,paired.choice(preview,j%2))
    votes,least=map(col,("consensus","minimum"))
    assert all(x.dtype.kind in "iu" and np.isin(x,np.arange(5,11)).all() for x in (votes,least))
    assert np.array_equal(least,votes.reshape(-1,8).min(axis=1)[g])
    assert np.array_equal(votes,votes[8*g+(truth^d^owner[::8][g])])
    assert np.count_nonzero(least[::8]>=6)==175
    assert (votes==5).sum()==4*59
    all_runs={}
    for mode in ("primary","exchange"):
        raw,_=paired.grades(rows,mode,slot)
        assert np.all(np.where(raw["score"]==1,raw["votes"]==votes[:,None],
                               raw["votes"]<=10-votes[:,None]))
        for x in raw.values():orient(x,slot)
        all_runs[mode]=raw
    a,b=all_runs.values()
    checks=paired.compare(rows,"layout_diff",a,b,slot)
    diff={}
    for key in paired.LAYOUT:
        x=np.asarray([r["layout_diff"][key] for r in rows])
        pick,reverse=orient(x,slot)
        diff[key]=dict(all=int(x.sum()),requests=int(x.any(axis=1).sum()),
                       selected=int(pick.sum()),selected_requests=int(pick.any(axis=1).sum()),
                       opposite=int(reverse.sum()),by_cell=dict(zip(LABELS,pick.sum(axis=0).tolist())))
        assert checks["flags"][key]==diff[key]["all"]
    return dict(group=g,polarity=j%2,slot=slot,actual=truth,swap=swap,display=d,
                tie=preview[:,0]==preview[:,1],majority=least>=6),all_runs,diff


def terms(y):
    """All observables optimized over the same eight calls for each request."""
    b,o=y[0],y[7]
    g=(1-b)*o
    z={"gain":g}
    for i in range(8):
        z["all_"+LABELS[i]]=y[i]
        z["gain_"+LABELS[i]]=g*y[i]
    singles=sum(y[k] for k in SINGLES)
    doubles=sum(y[k] for k in DOUBLES)
    z.update(one=g*int(singles>0),two=g*int(not singles and doubles>0),
             three=g*int(not singles and not doubles))
    for k,other in zip(SINGLES,DOUBLES,strict=True):
        key=LABELS[k]
        alone=y[k]
        failure=1-y[other]
        z["exclusive_"+key]=g*alone*int(singles==1)
        z["loss_"+key]=g*failure
        z["all_omissions_"+key]=g*alone*int(singles==1)*failure
        for a,c in product((0,1),repeat=2):
            z["cross_"+key+"_"+str(a)+str(c)]=g*int((alone,failure)==(a,c))
    for a,c in COMP:
        z[pairname(a,c)]=g*(y[a]-y[c])
    for a,c in (*PREFIX,(1,7)):
        key=pairname(a,c)
        for pre,eligible in (("all_",1),("gain_",g)):
            z[pre+key]=eligible*(y[a]-y[c])
            z[pre+key+"_wins"]=eligible*y[a]*(1-y[c])
            z[pre+key+"_losses"]=eligible*y[c]*(1-y[a])
    h=(1-b)*y[5]
    t=(1-y[2])*o
    z.update(balanced=h,skewed=t,common=h*t)
    for label,(m,c) in PROFILES.items():
        z["ordinary_"+label]=g*(y[m]-y[c])
        if label in ("QP","PQ"):
            z["fixed_"+label]=(h if label=="QP" else t)*(y[m]-y[c])
            z["common_"+label]=h*t*(y[m]-y[c])
    # Indicator-level extrema are joint completions of this one request.
    signature="".join(str(v) for v in [y[i] for i in SINGLES]+[1-y[i] for i in DOUBLES])
    for i in range(64):
        key=format(i,"06b")
        z["joint_"+key]=g*int(signature==key)
    for label,w in (("QP",h),("PQ",t),("common",h*t)):
        z[label+"_kept"]=g*w
        z[label+"_added"]=(1-g)*w
        z[label+"_lost"]=g*(1-w)
    for a,c in product((0,1),repeat=2):
        base="stratum_"+str(a)+str(c)
        select=int((b,o)==(a,c))
        z[base]=select
        for i,j in (*PREFIX,(1,7)):
            name=base+"_"+pairname(i,j)
            z[name]=select*(y[i]-y[j])
            z[name+"_wins"]=select*y[i]*(1-y[j])
            z[name+"_losses"]=select*y[j]*(1-y[i])
    for label,(m,c) in PROFILES.items():
        for name,take in (("ordinary",g),("QP",h),("PQ",t),("common",h*t)):
            key="profile_"+name+"_"+label
            z[key]=take*(y[m]-y[c])
            z[key+"_wins"]=take*y[m]*(1-y[c])
            z[key+"_losses"]=take*y[c]*(1-y[m])
    for i,j in COMP:
        key=pairname(i,j)
        z[key+"_wins"]=g*y[i]*(1-y[j])
        z[key+"_losses"]=g*y[j]*(1-y[i])
    return z


COLUMNS=tuple(terms(ALL[0]))
MAP={v:i for i,v in enumerate(COLUMNS)}
VALUES=np.array([[terms_[k] for k in COLUMNS] for terms_ in map(terms,ALL)],dtype=np.int64)


def index(y):
    assert paired.binary(y) and y.ndim==2 and y.shape[1]==8
    return y.astype(np.int64)@(1<<np.arange(7,-1,-1))


@lru_cache(maxsize=6561)
def freedom(fixed,unknown):
    """The two integer masks encode fixed ones and unknowns on disjoint bits."""
    assert fixed&unknown==0 and 0<=fixed<=255 and 0<=unknown<=255
    cells=VALUES[(np.arange(256)&(255^unknown))==fixed]
    assert len(cells)==2**int(unknown).bit_count()
    return np.stack((cells.min(axis=0),cells.max(axis=0)))


def extremes(y,marked):
    idx=index(y)
    masks=index(marked)
    bounds=np.zeros((2,len(COLUMNS)),dtype=np.int64)
    cases=Counter(zip((idx & (255^masks)).tolist(),masks.tolist()))
    for (fixed,unknown),n in cases.items():bounds+=n*freedom(fixed,unknown)
    sums=VALUES[idx].sum(axis=0)
    assert (bounds[0]<=sums).all() and (sums<=bounds[1]).all()
    return {k:[int(v[0]),int(c),int(v[1])] for k,c,v in zip(COLUMNS,sums,bounds.T,strict=True)}


def summarize(x,g):
    c=int(x.sum())
    return dict(count=c,pairs=int(len(np.unique(g[x.astype(bool)]))))


def difference(a,b,sel,g):
    w=summarize((a==1)&(b==0)&sel,g)
    l=summarize((a==0)&(b==1)&sel,g)
    return dict(n=int(sel.sum()),groups=int(len(np.unique(g[sel]))),wins=w["count"],
                losses=l["count"],win_pairs=w["pairs"],loss_pairs=l["pairs"],
                net=w["count"]-l["count"])


def membership(main,other,g):
    return {k:summarize(x,g) for k,x in (("total",other),("kept",main&other),
                        ("lost",main&~other),("added",~main&other))}


def gains(y):
    return (y[:,0]==0)&(y[:,7]==1)


def census(y,g):
    sel=gains(y)
    single=y[:,SINGLES]
    missing=1-y[:,DOUBLES]
    signature=np.column_stack([single,missing])
    ids=signature@(1<<np.arange(5,-1,-1))
    joint={format(k,"06b"):summarize(sel&(ids==k),g) for k in range(64)}
    assert sum(v["count"] for v in joint.values())==int(sel.sum())
    table=VALUES[index(y)]
    assert np.all(table[:,MAP["one"]]+table[:,MAP["two"]]+table[:,MAP["three"]]==sel)
    support={}
    for name in COLUMNS:
        col=table[:,MAP[name]]
        v=summarize(col,g)
        v["positive_pairs"]=int(len(np.unique(g[col>0])))
        v["negative_pairs"]=int(len(np.unique(g[col<0])))
        support[name]=v
    comb={pairname(a,c):difference(y[:,a],y[:,c],sel,g) for a,c in COMP}
    # Observed fractions only. Never divide optimized endpoints.
    denominator=int(sel.sum())
    def fraction(c):return c/denominator if denominator else None
    names=[k for k in COLUMNS if k.startswith(("gain_","exclusive_","all_omissions_","cross_",
                  "loss_","joint_","ordinary_")) or k in ("one","two","three",*comb)]
    fractions={k:fraction(support[k]["count"]) for k in names}
    return dict(joint=joint,support=support,comparisons=comb,conditional=fractions)

def breakdown(y,g,mask):
    g,y=g[mask],y[mask]
    sel=gains(y)
    groups={str(a)+str(b):(y[:,0]==a)&(y[:,7]==b) for a,b in product((0,1),repeat=2)}
    groups.update(all=np.ones(len(y),dtype=bool))
    balances={k:{pairname(a,c):difference(y[:,a],y[:,c],subset,g)
                 for a,c in (*PREFIX,(1,7))} for k,subset in groups.items()}
    ordinary={k:difference(y[:,a],y[:,c],sel,g) for k,(a,c) in PROFILES.items()}
    retained=dict(zip(LABELS,y[sel].sum(axis=0).tolist()))
    return dict(requests=len(y),pairs=len(np.unique(g)),gain=summarize(sel,g),
                total=dict(zip(LABELS,y.sum(axis=0).tolist())),
                retained=retained,conditional={k:v/int(sel.sum()) if sel.any() else None for k,v in retained.items()},
                ordinary=ordinary,changes=balances)


def screens(y,opposite,g):
    """Evaluate sparse requests independently of the reference dense calculation."""
    n=len(y)
    groups=Counter(g.tolist())
    rows=[]
    for i,(j,v) in enumerate(zip(g.tolist(),y.tolist(),strict=True)):
        cols=[F(v[z]) for z in (0,7,3,4,1,6)]
        rows.append(Item(str(j),str(i),F(100,len(groups)*groups[j]),288,*cols))
    assert all(r.weight==F(100,n) for r in rows)
    main=gains(y)
    d={"QP":(y[:,0]==0)&(y[:,5]==1),"PQ":(y[:,2]==0)&(y[:,7]==1)}
    common=d["QP"]&d["PQ"]
    assert np.all(~common|main)
    opposite_ok=main&(opposite==0)
    sets=dict(ordinary=main,common=common,reverse=opposite_ok,**d)
    membership_={k:membership(main,v,g) for k,v in sets.items()}
    dense={k:{p:difference(y[:,a],y[:,b],v,g) for p,(a,b) in PROFILES.items()}
           for k,v in sets.items()}
    plan={}
    for mode,labels in MODES.items():
        requested=[]
        def lookup(uid,cell):
            i=int(uid)
            requested.append((uid,cell))
            return int(opposite[i] if cell=="opposite" else y[i,int(cell,2)])
        answer=evaluate(rows,mode,lookup)
        assert requested==list(demand(rows,mode)) and len(set(requested))==len(requested)
        hits=Counter(cell for _,cell in requested)
        sparse={k:{"num":v.numerator,"den":v.denominator} for k,v in answer["points"].items()}
        for k in labels:
            dense_count=dense[k if mode in FIXED else "reverse"][k]["net"]
            assert answer["points"][k]==F(100*dense_count,n)
        wanted=set()
        baseline=set()
        for i,v in enumerate(y.tolist()):
            for k in labels:
                a,b=PROFILES[k]
                if mode in FIXED:
                    if k=="QP":
                        call="101"
                        allowed=v[0]==0
                    else:
                        call="010"
                        allowed=v[7]==1
                else:
                    call="opposite"
                    allowed=bool(main[i])
                if allowed:
                    baseline.add((str(i),call))
                    if v[a]!=v[b]:wanted.add((str(i),call))
        assert set(requested)==wanted
        plan[mode]=dict(naive=n*len(labels) if mode in FIXED else n,eligible=len(baseline),
                        queried=len(requested),distinct_requests=len({k for k,c in requested}),
                        calls=dict(hits),points=sparse)
    return dict(membership=membership_,dense=dense,screen=plan)


def outcome(y,marked,opposite,inputs,draws=DRAWS,order=RANK):
    g=inputs["group"]
    level=index(y)
    tab=VALUES[level]
    assert np.array_equal(g,np.repeat(np.arange(len(y)//8),8))
    terms_=tab[:,[MAP[pairname(a,c)] for a,c in COMP]]
    assert np.array_equal(terms_[:,0]-terms_[:,1],terms_[:,2])
    paired_scores=terms_.reshape(-1,8,len(COMP)).sum(axis=1)*12.5
    stats,info=paired.simultaneous([paired_scores],draws=draws,order=order,seed=SEED)
    limits={pairname(*k):v for k,v in zip(COMP,stats,strict=True)}
    for k,row in limits.items():assert row["value"]==100*int(tab[:,MAP[k]].sum())/len(y)
    bounds=extremes(y,marked)
    same=inputs["slot"]==inputs["actual"]
    sets={"all":np.ones(len(g),dtype=bool),"majority":inputs["majority"],
          "presence":inputs["polarity"]==0,"absence":inputs["polarity"]==1,
          "correct_choice":same,"wrong_choice":~same}
    raw={k:breakdown(y,g,v) for k,v in sets.items()}
    partial={k:extremes(y[v],marked[v]) for k,v in sets.items() if k!="all"}
    summary=census(y,g)
    screened=screens(y,opposite,g)
    assert screened["dense"]["ordinary"]==raw["all"]["ordinary"]
    for label,count in summary["joint"].items():assert bounds["joint_"+label][1]==count["count"]
    for lab in ("QP","PQ","common"):
        for change in ("kept","added","lost"):
            assert bounds[lab+"_"+change][1]==screened["membership"][lab][change]["count"]
    for label in ("ordinary","QP","PQ","common"):
        for region,d in screened["dense"][label].items():
            key="profile_"+label+"_"+region
            for k in ("wins","losses","net"):
                assert bounds[key+("_"+k if k!="net" else "")][1]==d[k]
    for label in ("00","01","10","11"):
        for k,v in raw["all"]["changes"][label].items():
            key="stratum_"+label+"_"+k
            for t in ("wins","losses","net"):
                assert bounds[key+("_"+t if t!="net" else "")][1]==v[t]
    assert all(x["count"]==bounds[k][1] for k,x in summary["support"].items())
    ycounts=np.bincount(level,minlength=256)
    return dict(n=len(g),groups=len(np.unique(g)),subgroups=raw,**summary,
                flags=dict(count=int(marked.sum()),by_cell=dict(zip(LABELS,marked.sum(axis=0).tolist())),
                           touched=summarize(np.any(marked,axis=1),g),
                           gain_touched=summarize(np.any(marked,axis=1)&gains(y),g)),
                bounds=bounds,subgroup_bounds=partial,profiles=screened,patterns=dict(zip((format(i,"08b") for i in range(256)),
                              ycounts.tolist())),limits=limits,bootstrap=info)


def decide(layout):
    """An observed comparison, a bootstrap check and a fixed-record check are distinct."""
    b=layout["bounds"]
    edges={};passed=set();above=set()
    for a,c in COMP:
        key=pairname(a,c)
        lo,count,hi=b[key]
        p=layout["limits"][key]
        for sign,left,right in ((1,a,c),(-1,c,a)):
            oriented=pairname(left,right)
            l=p["low"] if sign==1 else (None if p["high"] is None else -p["high"])
            lower=lo if sign==1 else -hi
            obs=count*sign>0 and b["gain"][1]>0
            robust=lower>0
            positive=l is not None and l>0
            if obs:above.add((left,right))
            if obs and positive and robust:passed.add((left,right))
            edges[oriented]=dict(net=sign*count,observed=obs,low=l,limit=positive,adverse=lower,robust=robust)
    def winners(pairs):
        return [LABELS[i] for i in SINGLES if all((i,t) in pairs for t in SINGLES if t!=i)]
    def last(pairs):return (4,2) in pairs and (1,2) in pairs
    conditions={"observed":winners(above),"prefix_last":last(above),
                "passes":winners(passed),"passes_last":last(passed)}
    all_positive=all(b["all_"+pairname(*k)][1]>0 for k in PREFIX)
    assert b["gain_101-111_losses"]==b["loss_010"]
    return dict(**conditions,edges=edges,consistent=all_positive,improves=b["all_101-111"][1]>0,
                preserves=b["gain"][1]>0 and b["loss_010"][1]==0,
                robust_preservation=b["gain"][0]>0 and b["loss_010"][2]==0,
                p_to_q=b["ordinary_PP"][1]<0<b["ordinary_QQ"][1])


def finish(runs,diff,identical_memberships):
    decisions={k:decide(v) for k,v in runs.items()}
    valid=bool(diff["score"]["all"]==0 and identical_memberships)
    d=list(decisions.values())
    assert len(d)==2
    eligible=lambda k:all(v[k] for v in d) and valid
    winners=[LABELS[i] for i in SINGLES if valid and all(LABELS[i] in v["passes"] for v in d)]
    return dict(grade_agreement=diff["score"]["all"]==0,membership_agreement=bool(identical_memberships),
                supported_winner=winners,supported_prefix_last=eligible("passes_last"),
                robust_preservation=all(v["robust_preservation"] for v in d),by_layout=decisions)


def analyze_rows(rows,draws=DRAWS,order=RANK):
    cov,all_runs,diff=build(rows)
    slot=cov["slot"]
    runs={}
    membership_=[]
    for mode,raw in all_runs.items():
        y,reverse=orient(raw["score"],slot)
        flags={k:orient(raw[k],slot)[0] for k in ("tie","first","cap","length")}
        marked=flags["tie"] | flags["cap"]
        run=outcome(y,marked,reverse,cov,draws,order)
        for name,x in {**{k:v for k,v in flags.items() if k!="length"},
                       "stopped_at_cap":(flags["length"]==24)&(flags["cap"]==0)}.items():
            run["flags"][name]=dict(zip(LABELS,x.sum(axis=0).tolist()))
        run["flags"]["all_rows"]={k:int(raw[k].sum()) for k in ("tie","first","cap")}
        membership_.append(np.stack([gains(y),(1-y[:,0])*y[:,5],(1-y[:,2])*y[:,7],
                                     gains(y)*(1-reverse)],axis=1))
        runs[mode]=run
    diff["membership"]=dict(zip(["ordinary","balanced","skewed","reverse"],
                                    (membership_[0]!=membership_[1]).sum(axis=0).tolist()))
    agree=np.array_equal(*membership_)
    decision=finish(runs,diff,agree)
    if decision["grade_agreement"]:
        assert agree
        for k in ("patterns","profiles","limits","joint","support","subgroups"):
            assert runs["primary"][k]==runs["exchange"][k]
    groups=cov["group"]
    wrong=cov["slot"]!=cov["actual"]
    preview={}
    for k,mask in (("all",np.ones(R,dtype=bool)),("presence",cov["polarity"]==0),
                   ("absence",cov["polarity"]==1),("majority",cov["majority"])):
        preview[k]=dict(total=summarize(mask,groups),errors=summarize(mask&wrong,groups),
                        ties=summarize(cov["tie"]&mask,groups))
    return dict(pairs=N,requests=R,preview=preview,layouts=runs,difference=diff,decision=decision)


def analyze(root=ROOT):
    data=json.loads(gzip.decompress((root/"factor"/"fxtext7.json.gz").read_bytes()))
    assert data.keys()=={"name","panel","blocks","exchange","examples"}
    assert (data["name"],data["panel"],data["blocks"],data["exchange"])==("fxtext7","text",N,"all")
    return analyze_rows(data["examples"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",default=ROOT,type=Path)
    args=ap.parse_args()
    print(json.dumps(analyze(args.root),sort_keys=True,allow_nan=False))
