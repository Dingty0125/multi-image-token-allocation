"""Retrospective signed accounting on the four query masks.

The preview direction is fixed. A for all requests equals H on gains plus E
elsewhere. H is the earlier recovery statistic in signed units. Each endpoint
below pertains to a single term and a single column on the recorded inputs.
"""
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse
import json
from . import prefix_roles as locked

COLUMNS=("A","H","E")
TERMS=("P","V","D","Q","Q-V","D-P","Q-D","V-P")


def vector(p,v,d,q):
    return (p,v,d,q,q-v,d-p,q-d,v-p)


def values(bits):
    b,o,mp,cp,mv,cv,md,cd,mq,cq=bits
    net=vector(mp-cp,mv-cv,md-cd,mq-cq)
    empty=(0,)*len(net)
    return net+(net+empty if (b,o)==(0,1) else empty+net)


@lru_cache(maxsize=3**10)
def limits(pattern):
    options=[(0,1) if b==-1 else (b,) for b in pattern]
    cols=tuple(zip(*(values(bits) for bits in product(*options)),strict=True))
    return tuple(map(min,cols)),tuple(map(max,cols))


def layout(examples,field,check):
    n=len(TERMS)
    assert TERMS==locked.TERMS and len(examples)==check["records"]
    total=[0]*(3*n)
    lower=total.copy()
    upper=total.copy()
    for row in examples:
        bits,flags=locked.parse(row[field],row["slot"])
        pattern=tuple(-1 if f else b for b,f in zip(bits,flags,strict=True))
        lo,hi=limits(pattern)
        for j,x in enumerate(values(bits)):
            assert lo[j]<=x<=hi[j]
            total[j]+=x
            lower[j]+=lo[j]
            upper[j]+=hi[j]
    scores=check["success"]
    whole=vector(*(scores["M"+k]-scores["C"+k] for k in TERMS[:4]))
    result={}
    for i,k in enumerate(TERMS):
        row={}
        for j,col in enumerate(COLUMNS):
            a=i+n*j
            row[col]=dict(count=total[a],range=[lower[a],upper[a]])
        assert row["A"]["count"]==whole[i]==row["H"]["count"]+row["E"]["count"]
        assert row["H"]["count"]==check["totals"][k]
        assert row["H"]["range"]==check["flagged"]["ranges"][k]
        result[k]=row
    signs=[("P","A",-1),("V","A",1),("P","H",-1),("V","H",-1)]
    def matches(f):
        return all(s*f(result[k][c],s)>0 for k,c,s in signs)
    return dict(terms=result,observed=matches(lambda z,s:z["count"]),
                adverse=matches(lambda z,s:z["range"][0 if s>0 else 1]))


def analyze(root=locked.ROOT):
    root=Path(root)
    out={}
    for name in locked.GRIDS:
        checked,_=locked.panel(root,name)
        rows=locked.get(root/"prefix_roles"/(name+".json.gz"))["examples"]
        x=dict(records=len(rows),panel=checked["panel"])
        for field in ("primary","exchange"):
            x[field]=layout(rows,field,checked[field])
        out[name]=x
    return dict(columns=list(COLUMNS),terms=list(TERMS),panels=out)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=locked.ROOT)
    print(json.dumps(analyze(p.parse_args().data),allow_nan=False,sort_keys=True))
