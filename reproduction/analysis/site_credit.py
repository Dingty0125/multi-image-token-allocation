"""Which improvements from O to Hard are already present on O's prefix?

Z keeps all the sites and prefix of O and changes both suffix multipliers.
These conditional comparisons reuse studied panels. The photo discordances
already implied an observed majority. No model is called here.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from math import lcm
from pathlib import Path

from . import hard_page as pages, hard_photo as photos
from .neutral_precision import exact, counts, integer_dot
from .policy_pairs import mass_band

DRAWS, ORDER, SEED = 100000, 99446, 26122053
DENOM = 180
METRICS = ("O", "Z", "Hard", "G", "R", "extra", "lost_h", "lost_z", "h_over_z")
TERMS = ("D", "N", "C")
ALL = METRICS + TERMS


def components(o, z, h):
    """Use the same grade in every role on each record."""
    assert 0 <= min(o,z,h) <= max(o,z,h) <= 1
    g = max(0,h-o)
    r = max(0,min(h,z)-o)
    e = max(0,z-max(h,o))
    lost_h, lost_z = max(0,o-h), max(0,o-z)
    over = max(0,h-z)
    assert h==o+g-lost_h and z==o+r+e-lost_z
    assert 0<=r<=g and g-r==max(0,h-max(o,z))<=over
    return (o,z,h,g,r,e,lost_h,lost_z,over,h-o,2*z-h-o,2*r-g)


def record(grades, flags):
    """At a weak-order vertex each free grade equals 0, 1 or a fixed grade."""
    # Equal tuples of ints and Fractions must keep distinct scalar types.
    assert len(grades)==len(flags)==3 and set(flags)<={0,1}
    fixed={a for a,b in zip(grades,flags,strict=True) if not b}
    vertices=sorted(fixed|{0,1})
    trials=product(*(vertices if b else [a] for a,b in zip(grades,flags,strict=True)))
    point=components(*grades)
    cols=list(zip(*(components(*a)[-3:] for a in trials),strict=True))
    low=tuple(min(t) for t in cols)
    high=tuple(max(t) for t in cols)
    assert all(a<=v<=b for a,v,b in zip(low,point[-3:],high,strict=True))
    return point+low+high


def summarize(values):
    c=dict(zip(ALL,values[:len(ALL)],strict=True))
    assert c["Hard"]==c["O"]+c["G"]-c["lost_h"]
    assert c["Z"]==c["O"]+c["R"]+c["extra"]-c["lost_z"]
    assert 0<=c["R"]<=c["G"] and c["G"]-c["R"]<=c["h_over_z"]
    assert c["D"]==c["Hard"]-c["O"]
    assert c["N"]==2*c["Z"]-c["O"]-c["Hard"]
    assert c["C"]==2*c["R"]-c["G"]
    if c["D"]>0:c["net_share"]=F(c["Z"]-c["O"],c["D"])
    if c["G"]>0:c["gross_share"]=F(c["R"],c["G"])
    return {k:str(x) for k,x in c.items()}


def vector_sum(vectors):
    return tuple(map(sum,zip(*vectors,strict=True)))


def subset(answers,index):
    return tuple(answers[i] for i in index)


def photograph(root):
    assert (photos.O,photos.Z,photos.H)==(6,7,3)
    bypanel={k:[[] for _ in range(n)] for k,(n,w) in photos.SIZES.items() if k!="familiar"}
    groups=("single","two","U")
    assert set(groups)==set(bypanel)
    ids=(photos.O,photos.Z,photos.H)
    errors=marked=0
    for row in photos.rows(photos.read(root)):
        if row.tag=="familiar":continue
        y=subset(row.y,ids)
        f=subset(row.flags,ids)
        errors+=row.error
        marked+=int(any(f))
        bypanel[row.tag][row.pair].append(record(y,f))
    totals={}
    for k in groups:
        n,width=photos.SIZES[k]
        assert len(bypanel[k])==n and all(len(g)==width for g in bypanel[k])
        totals[k]=[vector_sum(g) for g in bypanel[k]]
    assert [len(totals[k]) for k in groups]==[157,226,174]
    values=vector_sum([v for k in groups for v in totals[k]])
    details={}
    for j,key in enumerate(TERMS):
        hist=[Counter(v[9+j] for v in totals[k]) for k in groups]
        grade=dict(net=values[9+j],low=values[12+j],high=values[15+j])
        t=mass_band(hist,grade,DENOM)
        details[key]=t
    return dict(counts=summarize(values),family=details,preview_errors=errors,
                marked=marked,records=3132,pairs=557,
                panels={k:summarize(vector_sum(totals[k])) for k in groups})


def distribution(xs,draws,order):
    """Order simulated absolute deviations exactly before reporting decimals."""
    n=len(xs)
    assert draws.shape[1]==n and 1<=order<=len(draws)
    denom=lcm(*(x.denominator for x in xs))
    raw=[int(denom*x) for x in xs]
    assert all(F(v,denom)==x for x,v in zip(xs,raw,strict=True))
    total=sum(raw)
    ranked=sorted(abs(a-total) for a in integer_dot(draws,raw))
    distance=ranked[order-1]
    below=sum(int(v<distance) for v in ranked)
    through=sum(int(v<=distance) for v in ranked)
    assert below<order<=through
    return F(total,n*denom),F(distance,n*denom),below,through


def document(root,key,slots,draws):
    tags,raw,_,membership=pages.read(root,key,slots)
    assert (pages.O,pages.Z,pages.H)==(6,7,3)
    ids=(pages.O,pages.Z,pages.H)
    block=[[] for _ in range(173)]
    mistakes=marked=0
    for i,tag in enumerate(tags):
        g,_,_,_,s,ans=tag
        assert s==slots[i]
        ix=subset(pages.INDEX[s],ids)
        grades=tuple(exact(raw["score"][i,j]) for j in ix)
        flags=tuple(int(raw["cap"][i,j] or raw["tie"][i,j]) for j in ix)
        block[g].append(record(grades,flags))
        mistakes+=int(s!=ans)
        marked+=int(any(flags))
    assert all(block) and mistakes==126
    table=[tuple(F(100,len(b))*x for x in vector_sum(b)) for b in block]
    values=tuple(x/len(block) for x in vector_sum(table))
    details={}
    for j,term in enumerate(TERMS):
        observed,r,below,through=distribution([v[9+j] for v in table],draws,ORDER)
        low,high=values[12+j],values[15+j]
        assert low<=observed==values[9+j]<=high
        sign=int(observed>r and low>0)-int(observed< -r and high<0)
        details[term]=dict(net=list(map(str,(observed,low,high))),radius=str(r),sign=sign,
                           below=below,through=through,draws=len(draws),denominator=DENOM)
    return dict(counts=summarize(values),family=details,preview_errors=mistakes,
                marked=marked,records=834,components=173,membership=membership),tags


def analyze(root=pages.DATA):
    if not __debug__:raise RuntimeError("enable assertions")
    assert ORDER*DENOM>=(DENOM-1)*(DRAWS+1)>(ORDER-1)*DENOM
    panels={"photos":photograph(root)}
    slots=pages.preview.replay(root/"preview.json.gz")
    draws=counts(173,DRAWS,SEED)
    first=None
    for key in pages.KEYS:
        panels[key],ids=document(root,key,slots,draws)
        if first is None:first=ids
        assert ids==first
    assert DENOM==20*sum(len(p["family"]) for p in panels.values())
    return dict(panels=panels,draws=DRAWS,seed=SEED,order=ORDER,denominator=DENOM)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=pages.DATA)
    print(json.dumps(analyze(p.parse_args().data),sort_keys=True,indent=2))
