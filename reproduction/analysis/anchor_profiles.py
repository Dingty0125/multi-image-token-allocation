"""Costs and identification of two unmeasured anchors, plus an observed replay."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
import argparse
import gzip
import json
from pathlib import Path

from analysis import movement
from anchor_screen import MODES, linked, demand, evaluate, value
from onset_example import photos
from role_example import export

PHOTOS={"fmseen7":"familiar","fmnew7":"single"}
CODES=("QP","PQ")
REPLAY=("reverse-same","reverse-crossed","reverse")
EXTRA=("familiar-PQ","single-PQ")


def positive(x):
    return max(F(0),x)


def grids(root,key,exchange=False):
    if key in EXTRA:
        return tuple(list(export(root,key.split("-")[0],m,exchange)) for m in "PQ")
    if key in PHOTOS:
        return photos(PHOTOS[key],exchange,root)
    if exchange:raise ValueError("no full repeated layout in this panel")
    return movement.grids(root,key)


def read(root,key):
    return json.loads(gzip.decompress((root/(key+".json.gz")).read_bytes()))


def additional(rows,root,key,exchange=False):
    """Load the opposite direction for validation separately from the query plan."""
    is_photo=key in PHOTOS
    if is_photo:
        data=read(root/"photo_match",key)["examples"]
        branch="exchange" if exchange else "primary"
    else:
        data=read(root/"page_onset",key.split("-")[0])["examples"]
        field="exact" if key.endswith("-exact") else "score"
    reverse={}
    ids={}
    for item,raw in zip(rows,data,strict=True):
        def get(i):
            return F(str(v[i]))
        if is_photo:
            v=raw[branch]["score"]
            uid="-".join([PHOTOS[key],branch,str(raw["group"]),str(raw["display"]),str(raw["iteration"])])
            ids[uid]=uid
        else:
            v=raw[field]
            uid=str(len(ids)+1)
            ids[uid]=raw["input_group"]
        assert uid==item.request and item.group==str(raw["group"])
        assert len(v)==18 and v[:9:4]==v[9::4]
        slot=raw["slot"]
        assert slot in (0,1)
        j=1-2*slot
        indices=[4,4+j,4+3*j,4+4*j,13+j,13+3*j]
        assert [get(i) for i in indices]==[item.b,item.mp,item.cp,item.o,item.mq,item.cq]
        reverse[uid]=get(4-4*j)
        assert 0<=reverse[uid]<=1
    assert len(ids)==len(rows)
    if not is_photo:assert len(set(ids.values()))==831
    return reverse,ids


def diagonal_modes(rows):
    """Check exactly which additional reverse grades would need to be revealed."""
    plans={}
    for mode in REPLAY:
        calls=demand(rows,mode)
        assert len(set(calls))==len(calls) and all(a=="opposite" for _,a in calls)
        plans[mode]={k for k,_ in calls}
    assert plans["reverse"]==plans["reverse-same"]|plans["reverse-crossed"]
    return plans


def dense(row,rev):
    # Use direct threshold passes rather than any sparse intersection tests.
    m,c,n,d=row.mp,row.cp,row.mq,row.cq
    keys=(row.b,row.o,rev,m,c,n,d)
    edges=sorted(set((F(0),F(1))+keys))
    totals=Counter()
    for l,h in zip(edges,edges[1:]):
        if not (row.b<h<=row.o and rev<h):continue
        w=row.weight*(h-l)
        totals["gain"]+=w
        for label,a,b in (("PP",m,c),("QQ",n,d),("QP",n,c),("PQ",m,d)):
            totals[label]+=w*(int(a>=h)-int(b>=h))
    return totals


def replay(rows,root,key,exchange=False):
    # The planner sees only the six linked grades. The archive is already graded.
    plans=diagonal_modes(rows)
    reverse,ids=additional(rows,root,key,exchange)
    out={}
    for mode,names in plans.items():
        revealed=set()
        def lookup(uid,read):
            assert read=="opposite" and uid in names and uid not in revealed
            revealed.add(uid)
            return reverse[uid]
        ans=evaluate(rows,mode,lookup)
        assert names==revealed and len(names)==ans["queried"]
        mask=bytes(int(r.request in names) for r in rows)
        out[mode]=dict(records=len(names),inputs=len({ids[u] for u in names}),
                       mask=sha256(mask).hexdigest(),H=ans["points"])
    exact=Counter()
    for r in rows:exact.update(dense(r,reverse[r.request]))
    for mode,names in plans.items():
        assert all(out[mode]["H"][label]==exact[label] for label in MODES[mode])
        # No omitted record can change even if every missing grade is set adversarially.
        for row in rows:
            if row.request not in names:
                assert all(dense(row,F(0))[c]==dense(row,F(1))[c]==0 for c in MODES[mode])
    # The two P/Q grades can both agree even when a cross-pair differs and vice versa.
    a,b=plans["reverse-same"],plans["reverse-crossed"]
    return dict(records=len(rows),inputs=len(set(ids.values())),gain=exact["gain"],
                overlap=len(a&b),same_only=len(a-b),crossed_only=len(b-a),plans=out)


def fixed(rows):
    """All amounts are points per panel unless explicitly marked as counts."""
    g=sum(r.weight*positive(r.o-r.b) for r in rows)
    need=set(demand(rows,"fixed"))
    out={}
    expected=set()
    for label,anchor in (("QP","101"),("PQ","010")):
        lo=hi=base=above=below=F(0)
        # An unsigned recovery total or the eligible mass need different reads.
        unsigned=eligibility=active=0
        bits=[]
        for r in rows:
            b,o,w=r.b,r.o,r.weight
            m,c=r.controls(label)
            balanced=label=="QP"
            u,v=(b,F(1)) if balanced else (F(0),o)
            x=w*value(u,v,m,c)
            y=w*value(b,o,m,c)
            lo+=min(x,0)
            hi+=max(x,0)
            base+=y
            assert x*y>=0 and abs(x)>=abs(y)
            def extra(a,d):
                if balanced:return w*positive(a-max(d,b,o))
                return w*positive(min(a,b,o)-d)
            above+=extra(m,c)
            below+=extra(c,m)
            assert x-y==extra(m,c)-extra(c,m)
            eligibility+=int(u<v)
            unsigned+=int(u<min(v,max(m,c)))
            bits.append(int(bool(x)))
            if x:
                active+=1
                expected.add((r.request,anchor))
        assert active<=unsigned<=eligibility
        # For target direction C compute the strongest common retention
        # above which the simple difference bound rules out a nonnegative H.
        out[label]=dict(read=anchor,required=active,for_either_total=unsigned,for_gain=eligibility,
                        fixed_input_H=base,low=lo,high=hi,additional_M=above,additional_C=below,
                        sufficient_retention_ratio=(g+base+above)/g if g else None,
                        mask=sha256(bytes(bits)).hexdigest())
    assert need==expected
    assert all(out[c]["low"]<=out[c]["fixed_input_H"]<=out[c]["high"] for c in CODES)
    return dict(gain=g,budget=2*len(rows),required=len(need),
                touched=len({i for i,_ in need}),profiles=out)



def photos_witnesses(rows):
    """Exact completions on equal-weight binary records.  Labels follow QP, PQ."""
    n=len(rows)
    assert n and all(r.weight==F(100,n) and
                     set((r.b,r.o,r.mp,r.cp,r.mq,r.cq))<={0,1} for r in rows)
    gains={i for i,r in enumerate(rows) if r.b==0 and r.o==1}
    def pair(i):
        r=rows[i]
        return tuple(int(m-c) for m,c in map(r.controls,CODES))
    base=[sum(pair(i)[j] for i in gains) for j in (0,1)]
    assert max(base)<0
    targets=[1-x for x in base]

    def solve(first,second):
        # first and second specify the entire desired fixed-profile gain sets.
        # Keep ordinary anchor grades outside of the changed memberships.
        assert all(rows[i].b==0 for i in first)
        assert all(rows[i].o==1 for i in second)
        completions={}
        for i,r in enumerate(rows):
            t=(int(i in first) if not r.b else int(r.o))
            z=(int(i not in second) if r.o else int(r.b))
            completions[r.request,"101"]=t
            completions[r.request,"010"]=z
            assert (r.b<t)==(i in first) and (z<r.o)==(i in second)
        dense=[sum(pair(i)[j] for i in v) for j,v in enumerate((first,second))]
        result=evaluate(rows,"fixed",lambda k,a:completions[k,a])["points"]
        assert all(result[k]*n==100*dense[j] for j,k in enumerate(CODES))
        sizes=[len(first),len(second)]
        return dict(gains=sizes,common=len(first&second),net=dense,
                    modified=len((first^gains)|(second^gains)),
                    correct=[sum(completions[r.request,k] for r in rows) for k in ("101","010")])

    def additions(lead):
        arms=[]
        for j in (0,1):
            eligible=[i for i,r in enumerate(rows) if r.b==r.o==j and pair(i)[j]==lead]
            assert len(eligible)>=targets[j]
            arms.append(gains|set(eligible[:targets[j]]))
        return solve(*arms)

    add_tie=additions(0)
    add_win=additions(1)
    assert add_win["net"]==[1,1] and add_tie["net"]==base
    assert all(add_tie[k]==add_win[k] for k in ("gains","common","modified","correct"))
    assert add_win["common"]==len(gains) and add_win["modified"]==sum(targets)
    # Each changed record can improve either comparison by at most one.
    # Only an original gain with two negative signs can help by two.
    c2=sorted(i for i in gains if pair(i)==(-1,-1))
    tight=max(*targets,sum(targets)-len(c2))
    dropped=set(c2[:min(len(c2),max(targets))])
    for j in (0,1):
        candidates=sorted(i for i in gains if pair(i)[j]==-1 and pair(i)[1-j]==0)
        left=max(0,targets[j]-len(c2))
        assert len(candidates)>=left
        dropped.update(candidates[:left])
    assert len(dropped)==tight
    neutral=sorted(i for i in gains if pair(i)==(0,0))
    assert len(neutral)>=tight
    trim=solve(gains-dropped,gains-dropped)
    compare=solve(gains-set(neutral[:tight]),gains-set(neutral[:tight]))
    assert min(trim["net"])>0 and compare["net"]==base and trim["modified"]==tight
    assert all(trim[k]==compare[k] for k in ("gains","common","modified","correct"))
    return dict(ordinary=len(gains),net=base,common_C=len(c2),need=targets,
                add_tied=add_tie,add_favor_M=add_win,minimum_union=tight,
                drop_tied=compare,drop_favor_M=trim)


def analyze(root=movement.ROOT):
    samples={}
    for key in (*movement.LIBRARY,*EXTRA):
        rows=linked(*grids(root,key))
        report=dict(requests=len(rows),groups=len({r.group for r in rows}),width=rows[0].width,
                    fixed=fixed(rows))
        if key in PHOTOS or key.startswith("poeval"):
            report["one_way"]=replay(rows,root,key)
        if key in PHOTOS:report["witnesses"]=photos_witnesses(rows)
        if key in PHOTOS or key in EXTRA:
            copy=linked(*grids(root,key,True))
            # The two photo exporters name the same requests by different layout tags.
            for u,v in zip(rows,copy,strict=True):
                name=u.request.replace("-primary-","-exchange-") if key in PHOTOS else u.request
                assert name==v.request
                assert u==replace(v,request=u.request)
            assert fixed(copy)==report["fixed"]
            if key in PHOTOS:
                assert replay(copy,root,key,True)==report["one_way"]
                assert photos_witnesses(copy)==report["witnesses"]
            report["exchange"]=True
        else:
            report["exchange"]=False
        samples[key]=report
    return dict(contrast_order=list(CODES),panels=samples)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=movement.ROOT)
    print(json.dumps(analyze(parser.parse_args().data),sort_keys=True,default=float,allow_nan=False))
