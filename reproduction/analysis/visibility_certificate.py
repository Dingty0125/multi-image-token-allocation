"""Exact marginal laws and conservative bounds for a finite resampling quantile."""
from collections import Counter
from math import isqrt
from fractions import Fraction as F
from itertools import accumulate
import bisect
import json
import numpy as np
from .visibility_limit import NAMES,TAGS,TERMS,law,grouped,exact

SCALE=2**54
CAP=2**63-1
EDGES=((0,8),(1,9),(2,8),(3,9),(4,8),(5,9),(6,8),(7,9),
       (8,11),(9,11),(10,11),(11,13),(12,13),(14,10))


def cuts(stats):
    out=[]
    for k in NAMES:
        z=F(17,2)*F(stats[k]["var"])
        out.append(isqrt((z.numerator-1)//z.denominator))
    return out


def hist(g,tag,col):
    return Counter(g[tag][:,col,0].tolist())


def related(g,i,thresholds):
    """Exact overlap between a local tail and the corresponding total tail."""
    tag=TAGS[i//2]
    j=i%2
    a=law([hist(g,tag,j)])
    b=law([hist(g,t,j) for t in TAGS if t!=tag])
    s=sum(k*w for k,w in a.items())//sum(a.values())
    r=sum(k*w for k,w in b.items())//sum(b.values())
    c,d=thresholds[i],thresholds[8+j]
    index=sorted(b)
    cum=list(accumulate([b[k] for k in index],initial=0))
    joint=0
    for k,w in a.items():
        if abs(k-s)<=c:continue
        low=bisect.bisect_left(index,s+r-k-d)
        high=bisect.bisect_right(index,s+r-k+d)
        joint+=w*(cum[low]+cum[-1]-cum[high])
    return F(joint,sum(a.values())*sum(b.values()))


def step(p,q,dx,dy,mult):
    """Add a nonnegative integer multiple of the shifted array. Drop off-grid cells."""
    nx,ny=p.shape
    if abs(dx)>=nx or abs(dy)>=ny:return
    u=slice(max(0,dx),nx+min(0,dx))
    v=slice(max(0,dy),ny+min(0,dy))
    a=slice(max(0,-dx),nx-max(0,dx))
    b=slice(max(0,-dy),ny-max(0,dy))
    q[u,v]+=p[a,b]*mult


def floor_pair(vectors,c,d,wx,wy,scale=SCALE):
    """Forward recurrence for a lower bound. Input strata are lists of integer pairs."""
    assert 0<scale<=CAP and 0<=c<wx and 0<=d<wy
    p=np.zeros((2*wx+1,2*wy+1),dtype=np.int64)
    p[wx,wy]=scale
    for rows in vectors:
        n=len(rows)
        assert n>0 and scale*n<=CAP
        dist=Counter(rows)
        sx=sum(x for x,y in rows)
        sy=sum(y for x,y in rows)
        for i in range(n):
            dx=i*sx//n-(i+1)*sx//n
            dy=i*sy//n-(i+1)*sy//n
            q=np.zeros_like(p)
            for (u,v),mult in dist.items():
                step(p,q,u+dx,v+dy,mult)
            p=q//n
        assert p.min()>=0 and 0<=int(p.sum())<=scale
    mask=(abs(np.arange(-wx,wx+1))[:,None]>c)&(abs(np.arange(-wy,wy+1))[None,:]>d)
    return int(p[mask].sum()),int(p.sum())


def remaining(g,i,j,thresholds):
    a,b=i-8,j-8
    c,d=thresholds[i],thresholds[j]
    vectors=[list(zip(g[t][:,a,0].tolist(),g[t][:,b,0].tolist(),strict=True)) for t in TAGS]
    return floor_pair(vectors,c,d,2*c+1,2*d+1)


def forest(edges):
    components={i:i for i in range(len(NAMES))}
    for i,j in edges:
        x,y=components[i],components[j]
        if x==y:return False
        components={k:(x if v==y else v) for k,v in components.items()}
    return True


def upper_independent(g,stat):
    """On distinct panels use one coordinate each. These four events are independent."""
    product=F(1)
    factors=[]
    for index,t in enumerate(TAGS):
        cdf=[]
        for j,k in enumerate(TERMS[:2]):
            d=law([hist(g,t,j)])
            denominator=sum(d.values())
            pos=stat[t+"_"+k]["x"]
            z=F(stat["U_QQ"]["threshold"])*F(stat[t+"_"+k]["var"])
            cdf.append(F(sum(w for x,w in d.items() if (x-pos)**2<z),denominator))
        which=int(cdf[1]<cdf[0])
        product*=cdf[which]
        factors.append(NAMES[2*index+which])
    return product,factors


def proof():
    """A lower bound on simultaneous coverage uses the tree inequality.

    In any realization the edges induced by occurring events form a
    forest. Subtracting their number from the number of occurring
    events leaves at least one if the union occurs, and zero otherwise.
    """
    assert __debug__ and len(EDGES)==len(NAMES)-1 and forest(EDGES)
    g=grouped()
    stat=exact(g)
    b=cuts(stat)
    score=F(stat["familiar_QQ"]["strict_lower"],10**9)
    data=[]
    for i,j in EDGES:
        if i<8:
            assert j==8+i%2
            q=related(g,i,b)
            scale=10**12
            overlap=int(q*scale)
            retained=None
        else:
            assert j>=8
            overlap,retained=remaining(g,i,j,b)
            scale=SCALE
        score+=F(overlap,scale)
        data.append(dict(pair=[NAMES[i],NAMES[j]],scale=scale,lower=overlap,retained=retained))
    u,v=upper_independent(g,stat)
    lines={}
    for k,row in stat.items():
        lo,hi=row["strict_lower"],row["strict_upper"]
        if k=="familiar_QQ":lo=int(score*10**9)
        if k=="U_QQ":hi=-int((-u*10**9)//1)
        assert 0<=lo<=hi<=10**9 and (lo>=950_000_000 or hi<950_000_000)
        lines[k]=[lo,hi]
    return dict(names=list(NAMES),units=10**9,cuts=b,edges=data,independent=v,strict=lines)


if __name__=="__main__":
    print(json.dumps(proof(),indent=2,sort_keys=True))
