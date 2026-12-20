"""Recompute eligibility at matched nominal prefix totals, using one complete grid."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json

from .eight_choices import ROOT, SUBSETS, TAGS, SIZES, inputs, sample, simultaneous

# Alternative lower and upper anchor, first and second control, extra grade index.
PROFILE = {"QP":(0,5,1,4,5),"PQ":(2,7,3,6,2)}
TERMS = ("ordinary","matched","shift")
SETS = ("kept","left","joined")


def state(v,mode):
    b,o,m,c,_=PROFILE[mode]
    return int(v[0]<v[7]),int(v[b]<v[o]),v[m]-v[c]


@lru_cache(maxsize=2048)
def extrema(v,flags,mode):
    reads=[(0,1) if f else (x,) for x,f in zip(v,flags,strict=True)]
    def three(row):
        g,h,d=state(row,mode)
        return (g*d,h*d,(h-g)*d)
    seen=three(v)
    opts=[three(r) for r in product(*reads)]
    return tuple((obs,min(out),max(out)) for obs,out in zip(seen,zip(*opts),strict=True))


def lookup(v,mode):
    """Calculate the signed result directly. Consult the extra bit only when needed."""
    b,o,m,c,extra=PROFILE[mode]
    open_set=1-v[b] if mode=="QP" else v[o]
    if not open_set:
        return 0,0,0
    d=v[m]-v[c]
    if not d:
        return 1,0,0
    return 1,1,d*(v[extra] if mode=="QP" else 1-v[extra])


def check_lookup(v,mode,query,value):
    """Separate dense verification on measured grades, including a counterfactual bit flip."""
    extra=PROFILE[mode][-1]
    other=list(v)
    other[extra]=1-other[extra]
    _,h,d=state(v,mode)
    assert bool(query)==bool(d*(h-state(other,mode)[1]))
    assert value==d*h


def panel(samples,mode):
    values=Counter()
    rows={}
    for i,_,v,flags in samples:
        g,h,d=state(v,mode)
        # Ordered as both gain sets, ordinary only, matched only.
        if g or h:
            name="kept" if g and h else "left" if g else "joined"
            values[name+".size"]+=1
            values[name+".first"]+=int(d>0)
            values[name+".second"]+=int(d<0)
        open_set,query,value=lookup(v,mode)
        check_lookup(v,mode,query,value)
        values.update(eligible=open_set,read=query,replayed=value)
        if i not in rows:rows[i]=[[0,0,0] for _ in TERMS]
        for w,t in zip(rows[i],extrema(v,flags,mode),strict=True):
            for j,x in enumerate(t):w[j]+=x
    assert set(rows)==set(range(len(rows)))
    return values,list(rows.values())


def pool(panels,keys,mode):
    # Addition of signed counts must preserve negative partial sums.
    cells=Counter()
    groups=[]
    for k in keys:
        values,data=panels[k][mode]
        assert len(data)==SIZES[k][0]
        cells.update(values)
        groups.append(data)
    partitions={k:[cells[k+"."+t] for t in ("size","first","second")] for k in SETS}
    rows={}
    for i,t in enumerate(TERMS):
        hist=[Counter(row[i][0] for row in panel) for panel in groups]
        span=[sum(row[i][j] for panel in groups for row in panel) for j in range(3)]
        record=simultaneous(hist,span)
        positive=record.pop("stable")
        negative=span[0]<-record["radius"] and span[2]<0
        record["sign"]=1 if positive else -1 if negative else 0
        rows[t]=record
    def net(name):
        n,m,c=partitions[name]
        assert 0<=m+c<=n
        return m-c
    assert net("kept")+net("left")==rows["ordinary"]["net"][0]
    assert net("kept")+net("joined")==rows["matched"]["net"][0]==cells["replayed"]
    assert net("joined")-net("left")==rows["shift"]["net"][0]
    assert 0<=cells["read"]<=cells["eligible"]
    return dict(split=partitions,eligible=cells["eligible"],read=cells["read"],terms=rows,
                resolved_reversal=(rows["ordinary"]["sign"]*rows["matched"]["sign"]==-1))


def analyze(root=ROOT):
    if not __debug__:raise RuntimeError("enable assertions")
    result={}
    records=inputs(root)
    groups={k:{m:panel(sample(records[k],k,136 if k=="single" else 0),m) for m in PROFILE}
            for k in TAGS}
    for tag,keys in {**{k:(k,) for k in TAGS},**SUBSETS}.items():
        r={m:pool(groups,keys,m) for m in PROFILE}
        bound=1-sum(F(v["total"]-v["through"],v["total"]) for entry in r.values()
                    for v in entry["terms"].values())
        assert bound>=F(19,20)
        r["coverage_lower"]=str(bound)
        result[tag]=r
    return result


if __name__=="__main__":
    print(json.dumps(analyze(),indent=2,sort_keys=True))
