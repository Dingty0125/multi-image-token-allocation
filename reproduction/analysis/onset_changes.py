"""Distinguish extra correct answers from other ways an observed switch can disappear."""
import json
import argparse
from pathlib import Path
from collections import Counter
from itertools import product
from functools import lru_cache

from . import onset as o
from . import onset_results as results

CATEGORIES=("ineligible","winner_failed","M96","C384","both")
MEASURES=("lost","more_added","more_C384")


def classify(s):
    if s==o.F:return "retained"
    if not (s[0]==s[4]=="0" and s[3]==s[7]=="1"):return "ineligible"
    if s[2]=="0" or s[5]=="0":return "winner_failed"
    return {("1","0"):"M96",("0","1"):"C384",("1","1"):"both"}[s[1],s[6]]


def contribution(state):
    lost=int(state in CATEGORIES)
    added=int(state in CATEGORIES[2:])
    return lost,2*added-lost,2*int(state=="C384")-lost


@lru_cache(None)
def possibilities(q,p,native):
    """Count a loss only when the completed QR actually has the forward pattern."""
    shared=(0,3,4,7) if native else (4,7)
    assert all(q[t]==p[t] for t in shared)
    if any(u not in (v,"?") for u,v in zip(q,o.F,strict=True)):
        return frozenset({"absent"})
    # Once QR is forward, its shared endpoint bits are fixed even when flagged.
    opts=[(o.F[j],) if j in shared else ("0","1") if b=="?" else (b,) for j,b in enumerate(p)]
    states={classify("".join(z)) for z in product(*opts)}
    if "?" in q:
        states.add("absent")
    return frozenset(states)


def release(col,grade):
    return "".join("?" if "1" in (t,c) else d for d,t,c in
                   zip(col[grade],col["tie"],col["cap"],strict=True))


def partition(rows,grade,native):
    counts=Counter()
    clear=Counter()
    groups=set()
    bounds={k:[0,0] for k in MEASURES}
    for row in rows:
        q,p=row["QR"],row["PR"]
        a,b=release(q,grade),release(p,grade)
        x=classify(p[grade]) if q[grade]==o.F else "absent"
        assert (x=="C384")==((q[grade],p[grade])==(o.F,"00110111"))
        counts[x]+=1
        if x in CATEGORIES:groups.add(row["i"]//8)
        if "?" not in a+b:clear[x]+=1
        states=possibilities(a,b,native)
        assert x in states
        options=zip(*(contribution(t) for t in states),strict=True)
        for metric,r in zip(MEASURES,options,strict=True):
            bounds[metric][0]+=min(r)
            bounds[metric][1]+=max(r)
    def summarize(c):
        n=sum(c.values())
        total=sum(c[k] for k in CATEGORIES)
        extra=sum(c[k] for k in CATEGORIES[2:])
        assert n-c["absent"]==total+c["retained"]
        return dict(n=n,forward=n-c["absent"],retained=c["retained"],lost=total,
                    counts={k:c[k] for k in CATEGORIES},added=extra,
                    more_added=2*extra-total,more_C384=2*c["C384"]-total)
    found=summarize(counts)
    unflagged=summarize(clear)
    for name,(a,b) in bounds.items():
        assert a<=found[name]<=b
    return dict(observed=found,clear=unflagged,pairs=len(groups),bounds=bounds)


def analyze(root=o.DATA):
    history=o.before(o.load(root/"rktrain3.json.gz"))
    grid=results.validated(o.load(root/"oitrain3.json.gz"),history)
    out={}
    for path,num in (("fixed",55),("native",37)):
        rows=results.observations(grid,history,path)
        old=[r for r in rows if r["history"]["score"]==o.F]
        assert len(old)==num
        out[path]={g:{k:partition(t,g,path=="native") for k,t in (("original",old),("all",rows))}
                   for g in o.GRADES}
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grades",type=Path,default=o.DATA)
    print(json.dumps(analyze(p.parse_args().grades),sort_keys=True,allow_nan=False))
