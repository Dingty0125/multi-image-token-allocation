"""Independent exhaustive threshold replay on a complete table."""
from collections import defaultdict
from statistics import fmean
import math
from .control_queries import FIELDS
from .control_budget import TAGS,ENDS


def intervals(*a):
    last=0.
    for t in sorted({x for row in a for x in row}|{1.}):
        if t>last:
            state=[]
            for b,m,c,o in a:
                state.append(2*int(m>=t)+int(c>=t) if b<t<=o else None)
            yield t-last,t,state
        last=t


def level(v):
    b,m,c,o=v
    cells=[0.]*4
    other=gain=h=0.
    for weight,t,(i,) in intervals(v):
        other+=weight*int(o<t<=b)
        if i is None:continue
        gain+=weight
        cells[i]+=weight
        h+=weight*((m>=t)-(c>=t))
    clipped=max(0,min(m,o)-b)-max(0,min(c,o)-b)
    assert abs(clipped-h)<=1e-12
    return (b,o,other,gain,*cells,h)


def pair(u,v):
    mat=[0.]*16
    x=[0.]*8
    d=(0,-1,1,0)
    for w,t,(a,b) in intervals(u,v):
        if a is not None and b is not None:
            mat[4*a+b]+=w
            x[0]+=w
            x[3]+=w*(d[b]-d[a])
        elif a is not None:
            x[1]+=w
            x[5]-=w*d[a]
        elif b is not None:
            x[2]+=w
            x[4]+=w*d[b]
        x[6]+=w*((d[b] if b is not None else 0)-(d[a] if a is not None else 0))
        x[7]+=w*((b is not None)-(a is not None))
    return (*x,*mat)


def reference(source):
    """Verifier may read all four grades. No data from this function enter a selector."""
    out={}
    for f in FIELDS:
        raw=defaultdict(list)
        for r in source:
            v={}
            for j,k in enumerate(("n1","n2","n3","n4","f1","f2","f3")):
                a=r[f][7*j:7*j+7]
                d=r["slot"]
                v[k]=(a[0],*a[1+d::2])
                assert len(v[k])==4 and all(0<=x<=1 for x in v[k])
                raw[k].append(level(v[k]))
            raw["fixed"].append(pair(v["f1"],v["n4"]))
            raw["native"].append(pair(v["n1"],v["n4"]))
        assert set(raw)==set(TAGS)|set(ENDS)
        def collapse(z):
            ans=defaultdict(list)
            for r,y in zip(source,z,strict=True):ans[r["group"]].append(y)
            m={g:tuple(map(fmean,zip(*li,strict=True))) for g,li in ans.items()}
            return z,m,tuple(map(fmean,zip(*m.values(),strict=True)))
        out[f]={k:collapse(v) for k,v in raw.items()}
    return out


def component(status,kind,x,y,binary=False):
    z=status.setdefault(kind,dict(comparisons=0,max_error=0.,mismatches=0))
    z["comparisons"]+=1
    if x is None or y is None:
        if x is y:return
        raise ValueError("missing ratio")
    err=abs(x-y)
    z["max_error"]=max(z["max_error"],err)
    if not math.isfinite(err) or err>1e-12 or (binary and y!=x):
        z["mismatches"]+=1
        raise ValueError((kind,x,y))


def verify(status,test,full,binary):
    assert set(test[1])==set(full[1])
    for a,b in zip(test[0],full[0],strict=True):
        for x,y in zip(a,b,strict=True):component(status,"request",x,y,binary)
    for g,u in test[1].items():
        for x,y in zip(u,full[1][g],strict=True):component(status,"group",x,y)
    for x,y in zip(test[2],full[2],strict=True):component(status,"panel",x,y)


def compare_summary(status,x,y):
    if isinstance(y,dict):
        if x.keys()!=y.keys():raise ValueError("key mismatch")
        for key,value in y.items():compare_summary(status,x[key],value)
    elif isinstance(y,list):
        for a,b in zip(x,y,strict=True):compare_summary(status,a,b)
    elif type(y) is int:
        if type(x) is not int or x!=y:raise ValueError("count mismatch")
        component(status,"summary",x,y)
    else:
        component(status,"summary",x,y)
