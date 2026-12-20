"""A finite suffix menu on one equal-site prefix. No new model inference.

Use the measured grades only. The answer-aware maximum is a diagnostic,
never an executable choice rule. All arithmetic in the empirical cutoffs
uses integer counts of whole-pair resamples.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import NamedTuple
import gzip
import json
import math

from . import eight_choices as prior
from .photo_pool import law

ROOT=Path(__file__).resolve().parents[1]/"data"
TAGS=prior.TAGS
MASS=(0,9,18,36,72,144,216,252,270,279,288)
FIRST=(1,2,10,12,3,4,5,14,16,6,7)
B=MASS.index(144)
Q=MASS.index(252)
R,O=11,12
NAMES=tuple(str(v) for v in MASS)+("101","111","maximum","keep","total","polarity")
RULES=NAMES[-3:]
COMPARE=(("101","maximum"),("101","252"),
         *((rule,base) for rule in RULES for base in ("252","101")))
TESTS=("remaining","101-maximum.kept",*(k+"-252.hits" for k in RULES),
       *(k+"-101.kept" for k in RULES))
assert len(NAMES)==17 and len(set(NAMES))==17 and len(TESTS)==8


class Row(NamedTuple):
    tag:str
    pair:int
    neg:int
    display:int
    iteration:int
    error:int
    gain:int
    y:tuple
    flags:tuple


def projection(entry):
    """Canonical grade columns for ascending mass on the actual predicted slot."""
    x,y=entry["preview"]
    neg=entry["iteration"]%2
    assert math.isfinite(x) and math.isfinite(y)
    slot=int(y<x if neg else y>x)
    assert slot==entry["slot"] and type(entry["slot"]) is int
    keep=(FIRST if slot==0 else FIRST[::-1])+((15,8) if slot==0 else (11,0))
    assert len(set(keep))==13 and keep[B]==4 and keep[Q]==(14,12)[slot]
    a=entry["primary"]
    assert set(a)=={"score","votes","length","cap","first","tie"}
    for k,v in a.items():
        assert len(v)==18 and v[:9:4]==v[9::4]
        assert all(type(q) is int for q in v)
        if k in ("score","cap","first","tie"):assert set(v)<={0,1}
    count,least=entry["consensus"],entry["minimum"]
    assert type(count) is type(least) is int and 5<=least<=count<=10
    for hit,v in zip(a["score"],a["votes"],strict=True):
        assert v==count if hit else 0<=v<=10-count
    for length,first,tie in zip(a["length"],a["first"],a["tie"],strict=True):
        assert length>1 or first==tie
    assert all(1<=n<=24 for n in a["length"])
    assert all(i<=j for i,j in zip(a["first"],a["tie"],strict=True))
    assert all(not f or n==24 for n,f in zip(a["length"],a["cap"],strict=True))
    return (tuple(a["score"][j] for j in keep),
            tuple(a["cap"][j] | a["tie"][j] for j in keep))


def rows(root=ROOT):
    data=json.loads(gzip.decompress((root/"mass11/sweval7.json.gz").read_bytes()))
    assert (data["name"],data["panel"],data["blocks"],data["exchange"])==("sweval7","menu",693,"dev")
    records=data["examples"]
    assert len(records)==4220
    past=prior.inputs(root)
    assert tuple(past)==TAGS
    offset=index=0
    for tag,items in past.items():
        n,m=prior.SIZES[tag]
        old=prior.sample(items,tag,136 if tag=="single" else 0)
        for j,(pair,error,grades,flags) in enumerate(old):
            r=records[index]
            a=items[j]
            step=j%m
            flip,h=divmod(step,m//2)
            assert (r["group"],r["display"],r["iteration"])==(offset+pair,flip,h)
            assert all(r[k]==a[k] for k in ("annotated","consensus","minimum","swapped","iteration","display"))
            assert r["preview"]==records[index^1]["preview"]
            assert r["annotated"]==1-records[index^1]["annotated"]
            y,marks=projection(r)
            # The original O and B define the frozen set. Verify common
            # choices and reported numerical grades separately on all calls.
            assert r["slot"]==a["slot"] and r["preview"]==a["preview"]
            for new,previous in ((B,0),(Q,1),(R,5),(O,7)):
                assert (y[new],marks[new])==(grades[previous],flags[previous])
            yield Row(tag,pair,h%2,flip,h,error,int(grades[0]<grades[7]),y,marks)
            index+=1
        offset+=n
    assert index==4220 and offset==693


def ranking(block,negative=None):
    tail=[]
    if negative is not None:block=[r for r in block if r.neg==negative]
    assert block
    for i,m in enumerate(MASS):
        tail.append((m,sum(r.gain*r.y[i] for r in block),sum(r.y[i] for r in block)))
    return tail


def order(counts,objective):
    assert objective in ("keep","total")
    i=1 if objective=="keep" else 2
    return sorted(counts,key=lambda x:(-x[i],-x[3-i],abs(x[0]-144),x[0]))


def choose(block):
    assert block and all(r.tag=="familiar" for r in block)
    complete=ranking(block)
    separate=[ranking(block,t) for t in (0,1)]
    ranks=dict(keep=order(complete,"keep"),total=order(complete,"total"),
               with_cue=order(separate[0],"keep"),without_cue=order(separate[1],"keep"))
    settings=tuple(v[0][0] for v in ranks.values())
    return settings,ranks


def calibrate(familiar):
    assert len(familiar)==1088 and Counter(r.pair for r in familiar)==Counter({k:8 for k in range(136)})
    settings,table=choose(familiar)
    leave=Counter(choose([r for r in familiar if r.pair!=j])[0] for j in range(136))
    return dict(selected=list(settings),ranking=table,leave_one_pair_out=[[*v,n] for v,n in sorted(leave.items())])


def action_indices(settings,neg):
    assert len(settings)==4 and neg in (0,1)
    keep,total=settings[:2]
    return tuple(MASS.index(v) for v in (keep,total,settings[2+neg]))


def scores(y,settings,neg):
    selected=action_indices(settings,neg)
    return dict(zip(NAMES,(*y,max(y[:11]),*(y[k] for k in selected)),strict=True))


def metrics(y,settings,neg,gain):
    s=scores(y,settings,neg)
    g=int(y[B]<y[O]) if gain is None else gain
    # Fixing the gain mask leaves it unchanged even if a qualifying
    # grade is allowed to flip. Re-evaluation uses that grade only once.
    values={"gain":g,"remaining":g*(1-s["maximum"])}
    for name,v in s.items():
        values[name+".hits"]=v
        values[name+".kept"]=g*v
        values[name+".miss"]=g*(1-v)
        values[name+".lost"]=y[O]*(1-v)
        values[name+".outside"]=(1-g)*y[O]*(1-v)
        values[name+".extra"]=(1-y[O])*v
    for left,right in COMPARE:
        gap=s[left]-s[right]
        key=left+"-"+right
        values[key+".hits"]=gap
        values[key+".kept"]=g*gap
    for name in ("maximum",*RULES):
        v=s[name]
        values[name+".rescued"]=g*(1-y[Q])*v
        values[name+".forfeit"]=g*y[Q]*(1-v)
        values[name+".outgain"]=g*v*(1-y[R])
        values[name+".outmiss"]=g*(1-v)*y[R]
    # These categories can overlap. E.g. rescue only by suppressing
    # the predicted image requires both an endpoint and reversal.
    near=max(y[Q+1:11])
    mild=max(y[B+1:Q])
    below=max(y[:B])
    rescued=g*(1-y[Q])*s["maximum"]
    values["end_only"]=rescued*(1-max(y[1:10]))
    values["same_direction"]=rescued*max(mild,near)
    values["interior_direction"]=rescued*max(y[B+1:10])
    values["reverse_only"]=rescued*(1-max(y[B:11]))*below
    values["equal_only"]=rescued*y[B]*(1-max((*y[:B],*y[B+1:11])))
    values["need_stronger"]=rescued*(1-max(y[:Q+1]))
    values["need_weaker"]=rescued*(1-max((*y[:B+1],*y[Q:11])))
    values["suppress_pred_only"]=rescued*(1-max(y[1:11]))
    values["suppress_other_only"]=rescued*(1-max(y[:10]))
    values["both_ends_only"]=rescued*(1-max(y[1:10]))*y[0]*y[10]
    values["either_direction"]=rescued*below*max(mild,near)
    return values


@lru_cache(maxsize=256)
def envelope(y,flags,settings,neg,gain):
    """Sharp marginal endpoints, sharing each physical reading within a row."""
    v=metrics(y,settings,neg,gain)
    if not any(flags):return {k:(z,z,z) for k,z in v.items()}
    lo=v.copy()
    hi=v.copy()
    choices=[(0,1) if f else (a,) for a,f in zip(y,flags,strict=True)]
    for z in product(*choices):
        if z==y:continue
        for k,t in metrics(z,settings,neg,gain).items():
            if t<lo[k]:lo[k]=t
            if t>hi[k]:hi[k]=t
    return {k:(t,lo[k],hi[k]) for k,t in v.items()}


def merge(pieces):
    return {k:list(map(sum,zip(*(r[k] for r in pieces),strict=True))) for k in pieces[0]}


def panel(records,settings):
    group=defaultdict(list)
    active=[]
    for r in records:
        z=envelope(r.y,r.flags,settings,r.neg,r.gain)
        group[r.pair].append(z)
        active.append(envelope(r.y,r.flags,settings,r.neg,None))
    groups=[merge(group[j]) for j in range(len(group))]
    return groups,merge(active)


def summarize(records,groups,active,settings):
    data=merge(groups)
    check=merge(active)
    assert all(data[k][0]==check[k][0] for k in data)
    main=lambda v:data[v][0]
    assert main("gain")==sum(r.gain for r in records)
    assert main("252.miss")==main("remaining")+main("maximum.rescued")
    assert main("maximum.miss")==main("remaining")
    assert main("maximum.forfeit")==0
    assert main("maximum.rescued")==main("reverse_only")+main("same_direction")
    assert main("suppress_pred_only")+main("suppress_other_only")+main("both_ends_only")==main("end_only")
    assert main("101-maximum.kept")==main("maximum.outmiss")-main("maximum.outgain")
    assert main("111.kept")==main("gain") and not main("144.kept")
    for k in NAMES:
        assert main(k+".kept")+main(k+".miss")==main("gain")
        assert main(k+".hits")==main("111.hits")+main(k+".extra")-main(k+".lost")
        assert main(k+".lost")==main(k+".miss")+main(k+".outside")
    for k in RULES:
        assert main(k+".kept")==main("252.kept")+main(k+".rescued")-main(k+".forfeit")
    for k in ("maximum","111"):
        assert check[k+".kept"][2]<=check["gain"][2]
    assert check["144.kept"]==check["111.miss"]==[0,0,0]
    md=dict(pairs=len(groups),requests=len(records),errors=sum(r.error for r in records),
            gains_after_error=sum(r.gain*r.error for r in records),
            marked=sum(sum(r.flags) for r in records),marked_requests=sum(any(r.flags) for r in records))
    def subset(row):
        # Deletion is distinct from freeing a marked grade. Hold the
        # three calibration choices fixed under both sensitivity checks.
        clean=[r for r in records if not any(r.flags[i] for i in row)]
        return dict(requests=len(clean),pairs=len({(r.tag,r.pair) for r in clean}),
                    values={} if not clean else
                    {k:v[0] for k,v in merge([envelope(r.y,(0,)*13,settings,r.neg,None)
                                               for r in clean]).items()})
    return dict(meta=md,frozen=data,recount=check,
                unmarked_anchors=subset((B,O)),unmarked_all=subset(range(13)),
                by_direction=[dict(polarity=neg,requests=sum(r.neg==neg for r in records),
                                   gains=sum(r.gain for r in records if r.neg==neg),
                                   scores=ranking(records,neg)) for neg in (0,1)])


def simultaneous(histograms,observed):
    central,low,high=observed
    mass=law(histograms)
    total=sum(mass.values())
    assert total==math.prod(sum(h.values())**sum(h.values()) for h in histograms)
    assert sum(x*n for x,n in mass.items())==central*total
    variance=sum(sum(k*k*c for k,c in h.items())-F(sum(k*c for k,c in h.items())**2,sum(h.values()))
                 for h in histograms)
    assert sum((x-central)**2*n for x,n in mass.items())==variance*total
    distance=Counter()
    for y,n in mass.items():distance[abs(y-central)]+=n
    below=0
    for radius in sorted(distance):
        if 160*(below+distance[radius])>=159*total:break
        below+=distance[radius]
    through=below+distance[radius]
    assert 160*below<159*total<=160*through
    passes=int(central>radius and low>0)-int(central<-radius and high<0)
    return dict(histograms=[sorted([k,c] for k,c in h.items()) for h in histograms],
                radius=radius,net=observed,below=below,through=through,total=total,variance=str(variance),sign=passes)


def analyze(root=ROOT):
    samples={k:[] for k in TAGS}
    for r in rows(root):samples[r.tag].append(r)
    assert sum(map(len,samples.values()))==4220
    selection=calibrate(samples["familiar"])
    settings=tuple(selection["selected"])
    parts={tag:panel(records,settings) for tag,records in samples.items()}
    results={}
    for tag,sub in [*((t,[t]) for t in TAGS),("evaluation",TAGS[1:]),("pool",TAGS)]:
        records=[q for k in sub for q in samples[k]]
        groups=[g for k in sub for g in parts[k][0]]
        active=[parts[k][1] for k in sub]
        result=summarize(records,groups,active,settings)
        counts=ranking(records)
        result["ranks"]={a:order(counts,a) for a in ("keep","total")}
        results[tag]=result
    all_rows=results["pool"]
    assert all_rows["meta"]["errors"]==166 and all_rows["meta"]["gains_after_error"]==4
    assert [all_rows["frozen"][k][0] for k in ("gain","252.kept","101.kept")]==[522,361,477]
    family={}
    for key in TESTS:
        hist=[Counter(g[key][0] for g in parts[k][0]) for k in TAGS[1:]]
        assert list(map(lambda h:sum(h.values()),hist))==[157,226,174]
        family[key]=simultaneous(hist,results["evaluation"]["frozen"][key])
    return dict(selection=selection,panels=results,family=family)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(),indent=2,sort_keys=True,allow_nan=False))
