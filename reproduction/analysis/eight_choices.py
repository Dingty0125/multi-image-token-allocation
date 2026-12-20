"""All eight settings with the original photo prompts.

Aggregates use equal request weights. The six newly fixed contrasts apply
only to the 293 pairs whose two missing settings are filled in here.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
from pathlib import Path
import gzip
import json
import math
from .photo_pool import law

ROOT = Path(__file__).resolve().parents[1] / "data"
ARMS = tuple(f"{j:03b}" for j in range(8))
INDEX = ((4,14,2,5,7,15,16,8),(4,12,6,3,1,11,10,0))
TAGS = ("familiar","single","two","U")
LEVELS = ("all","gains","triple")
SUBSETS = {"completed":TAGS[:2], "previous":TAGS[2:], "all":TAGS}
SIZES = {"familiar":(136,8),"single":(157,4),"two":(226,8),"U":(174,4)}
PRIMARY = (("all","111"), ("all","100"), ("all","001"),
           ("gains","100"), ("gains","001"), ("triple","111"))


def load(root, file, name, n):
    obj=json.loads(gzip.decompress((root/(file+".json.gz")).read_bytes()))
    assert obj["name"]==Path(file).name and obj["panel"]==name and obj["exchange"]=="all"
    assert obj["blocks"]==n
    return obj["examples"]


def inputs(root=ROOT):
    fresh=load(root,"complete/fppair7","fill",293)
    assert len(fresh)==1716
    two=load(root,"factor/fxtext7","text",226)
    hint=load(root,"hint/hteval7","hint",174)
    assert len(hint)==2784 and all(r["word"]==i%4 for i,r in enumerate(hint))
    return dict(familiar=fresh[:1088],single=fresh[1088:],two=two,U=hint[::4])


def sample(rows, tag, offset=0):
    n, size=SIZES[tag]
    assert len(rows)==n*size
    for i,r in enumerate(rows):
        g,a=divmod(i,size)
        f,j=divmod(a,size//2)
        assert (r["group"],r["display"],r["iteration"])==(offset+g,f,j)
        assert r["preview"]==rows[i^1]["preview"] and r["annotated"]==1-rows[i^1]["annotated"]
        x,y=r["preview"]
        assert math.isfinite(x) and math.isfinite(y)
        slot=int(y<x if j%2 else y>x)
        assert slot==r["slot"] and r["annotated"] in (0,1)
        assert r["primary"]==r["exchange"]
        assert all(len(v)==18 and not any(v) for v in r["layout_diff"].values())
        z=r["primary"]
        for k in ("score","cap","tie"):
            h=z[k]
            assert len(h)==18 and all(type(v) is int and v in (0,1) for v in h)
            assert h[:9:4]==h[9::4]
        assert len(set(INDEX[slot]))==8
        grades=tuple(z["score"][j] for j in INDEX[slot])
        flags=tuple(z["tie"][j] | z["cap"][j] for j in INDEX[slot])
        yield g, int(r["annotated"]!=slot), grades, flags


def leaders(scores):
    """Intervals (both endpoints included) on a>=1 attaining the upper envelope."""
    result={}
    for label,(a,b) in scores.items():
        # With z=price-1 >=0, require a-d + z(b-e)>=0 for every competitor.
        lo,hi=F(0),None
        for d,e in scores.values():
            if b==e and a<d:
                hi=F(-1)
                break
            if b>e:
                lo=max(lo,F(d-a,b-e))
            if b<e:
                t=F(d-a,b-e)
                hi=t if hi is None else min(hi,t)
        if hi is None or lo<=hi:
            result[label]=[str(1+lo),None if hi is None else str(1+hi)]
    return result


def effects(y):
    """Each net is 101 minus the named arm. Re-evaluate both anchors every time."""
    b,t,o=y[0],y[5],y[7]
    g=(1-b)*o
    d={"gain":g,"loss":b*(1-o),"O":o,"B":b}
    for v,a in zip(ARMS,y,strict=True):
        d[v+".hits"]=a
        d[v+".kept"]=a*g
        d[v+".all"]=t-a
        d[v+".gains"]=g*(t-a)
        d[v+".triple"]=(1+2*g)*(t-a)
        d[v+".add"]=a*(1-o)
        d[v+".miss"]=(1-a)*g
        d[v+".other"]=(1-a)*b*o
    for i in (0,1,4,5):
        d[ARMS[i]+".prefix"]=y[i]-y[i+2]
    return d


@lru_cache(maxsize=1024)
def limits(y, flags):
    opts=[(0,1) if f else (v,) for v,f in zip(y,flags,strict=True)]
    values=[effects(row) for row in product(*opts)]
    return {k:(x,min(row[k] for row in values),max(row[k] for row in values))
            for k,x in effects(y).items()}


def tabulate(rows,tag):
    n,m=SIZES[tag]
    g=[];miss=errors=active=flagged=0
    for j,wrong,grades,flags in sample(rows,tag,136 if tag=="single" else 0):
        if len(g)==j:g.append([])
        assert len(g)==j+1
        a=limits(grades,flags)
        g[j].append(a)
        miss+=a["gain"][0]*wrong
        errors+=wrong
        active+=sum(flags)
        flagged+=int(any(flags))
    assert len(g)==n and all(len(x)==m for x in g)
    groups=[{k:tuple(map(sum,zip(*(r[k] for r in group),strict=True))) for k in group[0]}
            for group in g]
    return dict(errors=errors,missed_gains=miss,marked_calls=active,marked_requests=flagged,
                pairs=n,requests=n*m),groups


def combine(parts, names):
    groups=[group for name in names for group in parts[name][1]]
    meta={k:sum(parts[name][0][k] for name in names) for k in parts[names[0]][0]}
    assert len(groups)==meta["pairs"]
    counts={k:list(map(sum,zip(*(row[k] for row in groups),strict=True))) for k in groups[0]}
    lines={}
    for v in ARMS:
        r={k:counts[v+"."+k] for k in ("hits","kept","add","miss","other",*LEVELS)}
        raw=r["hits"][0]
        g=r["kept"][0]
        assert raw==counts["O"][0]+r["add"][0]-r["miss"][0]-r["other"][0]
        assert g==counts["gain"][0]-r["miss"][0]
        assert counts["101.hits"][0]-raw==r["all"][0]
        assert counts["101.kept"][0]-g==r["gains"][0]
        assert r["triple"][0]==r["all"][0]+2*r["gains"][0]
        r["value3"]=raw+2*g
        lines[v]=r
    assert counts["B"][0]+counts["gain"][0]-counts["loss"][0]==counts["O"][0]
    assert lines["111"]["miss"]==lines["111"]["other"]==[0,0,0]
    assert all(lines["101"][k]==[0,0,0] for k in LEVELS)
    prefix={v:counts[v+".prefix"] for v in ("000","001","100","101")}
    assert prefix["101"]==lines["111"]["all"]
    frontier=leaders({v:(r["hits"][0],r["kept"][0]) for v,r in lines.items()})
    assert frontier
    # At least one line preserving all ordinary gains eventually leads.
    # Another arm can retain all gains and beat 111 elsewhere.
    assert any(hi is None and lines[k]["kept"][0]==counts["gain"][0]
               for k,(_,hi) in frontier.items())
    return dict(meta=meta,gains=counts["gain"],losses=counts["loss"],arms=lines,
                prefix=prefix,envelope=frontier)


def simultaneous(hists,span):
    mass=law(hists)
    n=sum(mass.values())
    s=span[0]
    assert n==math.prod(sum(h.values())**sum(h.values()) for h in hists)
    assert sum(x*w for x,w in mass.items())==s*n
    var=sum(sum(u*u*c for u,c in h.items())-F(sum(u*c for u,c in h.items())**2,sum(h.values()))
            for h in hists)
    assert sum((x-s)**2*w for x,w in mass.items())==var*n
    distance=Counter()
    for x,w in mass.items():
        distance[abs(x-s)]+=w
    low=0
    for r in sorted(distance):
        if 120*(low+distance[r])>=119*n:break
        low+=distance[r]
    assert 120*low<119*n<=120*(low+distance[r])
    return dict(net=span,radius=r,below=low,through=low+distance[r],total=n,
                variance=str(var),range=[min(mass),max(mass)],stable=(s>r and span[1]>0),
                histograms=[sorted([v,c] for v,c in h.items()) for h in hists])


def analyze(root=ROOT):
    if not __debug__:
        raise RuntimeError("enable assertions")
    rows=inputs(root)
    parts={k:tabulate(rows[k],k) for k in TAGS}
    panels={k:combine(parts,[k]) for k in TAGS}
    pools={k:combine(parts,p) for k,p in SUBSETS.items()}
    family={}
    for t,v in PRIMARY:
        h=[Counter(r[v+"."+t][0] for r in parts[k][1]) for k in SUBSETS["completed"]]
        family[v+"."+t]=simultaneous(h,pools["completed"]["arms"][v][t])
    assert len(family)==6
    bound=1-sum(F(r["total"]-r["through"],r["total"]) for r in family.values())
    assert bound>=F(19,20)
    # Descriptive extension. No change to the six fixed comparisons.
    from .eight_policy import sensitivity
    by_name={k:[(y,flags) for _,_,y,flags in sample(rows[k],k,136 if k=="single" else 0)]
             for k in TAGS}
    cover={k:sensitivity((v for tag in SUBSETS.get(k,(k,)) for v in by_name[tag]),x)
           for k,x in {**panels,**pools}.items()}
    return dict(panels=panels,pools=pools,primary=family,coverage_lower=str(bound),sensitivity=cover)


if __name__=="__main__":
    print(json.dumps(analyze(),sort_keys=True,indent=2))
