"""An exact check of random matching variance using four distinct recipients.

The statistic conditions on the singleton, the questions and the response table.
It integrates the orientation of each edge before computing matching dispersion.
"""
from functools import lru_cache
from itertools import combinations
from math import comb
from fractions import Fraction as F
import numpy as np
from . import pairing_bounds as pairs
from .orientation import near

ORDERS=((1,0,3,2),(2,3,0,1),(3,2,1,0))


def factor(n):
    m=n-n%2
    assert n>=1
    return F(2*m*(m-2),n*n*(m-1)) if m>=4 else F(0)


def inclusion(z,d,scale):
    """Direct second moment by edge and disjoint edge inclusion, without local switches."""
    n=len(z)
    m=n-n%2
    if m<4:return F(0)
    variances=[]
    for u in pairs.removals(n):
        active=pairs.remaining(n,u)
        weights=[z[i][j] for i,j in combinations(active,2)]
        sum_all=sum(weights)
        sum_sq=sum(t*t for t in weights)
        incident=sum(sum(z[i][j] for j in active)**2 for i in active)
        disjoint=sum_all**2+sum_sq-incident  # ordered
        first=F(sum_all,m-1)
        second=F(sum_sq,m-1)+F(disjoint,(m-1)*(m-3))
        assert second>=first**2
        variances.append((second-first**2)/(2*n*d*scale)**2)
    return sum(variances)/len(variances)


@lru_cache(None)
def quartet(n):
    """One representative per four-set and unordered pair of different partitions."""
    assert 4<=n
    k=3*comb(n,4)
    rows=np.empty((k,4),int)
    donor=np.empty((2,k,4),int)
    for index,subset in enumerate(combinations(range(n),4)):
        for j,(i1,i2) in enumerate(combinations(range(3),2)):
            t=index*3+j
            rows[t]=subset
            for side,key in enumerate((i1,i2)):
                donor[side,t]=[subset[i] for i in ORDERS[key]]
    assert t+1==k and np.all(donor[0]!=donor[1]) and np.all(donor!=rows)
    return rows,donor


def design(long,slots):
    """These call indices and bounds require slot predictions only."""
    d,n=len(long),len(long[0])
    assert d in (1,2) and slots>=2 and n>=4
    assert all(len(row)==n and all(type(h) is int and 0<=h<slots for h in row) for row in long)
    recipients,donor=quartet(n)
    ids=np.arange(d*n*slots).reshape(d,n,slots)
    h=np.asarray(long)
    own=ids[np.arange(d)[:,None],np.arange(n),h].ravel()
    both=np.concatenate([ids[j,recipients,h[j][donor]] for j in range(d)],axis=2)
    assert both.shape==(2,len(recipients),4*d)
    changed=both[0]!=both[1]
    a=changed.sum(1)
    b=a/(8*d)
    assert np.all(b<=.5)
    t,k=np.nonzero(changed)
    queries=both[:,t,k].reshape(-1)
    probes=np.tile(t,2)
    assert len(queries)==2*a.sum()
    assert len(np.unique(probes*d*n*slots+queries))==len(queries)
    calls=set()
    for j in range(d):
        for i in range(n):
            choices=set(long[j][:i]+long[j][i+1:])
            if len(choices)>1:calls.update(int(ids[j,i,s]) for s in choices)
    assert calls==set(map(int,queries))
    return dict(n=n,d=d,m=slots,queries=queries,probes=probes,own=own,changed=changed,
                ids=both,cost=2*a,b=b,calls=len(calls),extra=len(calls-set(map(int,own))))


def check_point(values,long,design):
    """Compute each change exactly as a scaled integer by two independent paths."""
    d,n,m=[design[k] for k in ('d','n','m')]
    assert values.shape==(d,n,m+3)
    scale,y=pairs.integers(values)
    z=pairs.edges(y,long)
    dtype=object if scale>2**55 else np.int64
    flat=np.asarray(y,dtype=dtype)[:,:,:m].reshape(-1)
    a,b=flat[design['ids']]
    delta=(a-b).sum(1)
    assert np.all(np.abs(delta)<=design['changed'].sum(1).astype(object)*scale)
    rows,donor=quartet(n)
    edge=np.array(z,dtype=dtype)
    # Each edge occurs twice when indexing by all four of its endpoints.
    sums=edge[rows,donor].sum(2)
    assert np.array_equal(sums[0]-sums[1],2*delta)
    denominator=8*d*scale
    exact=F(sum(int(v)**2 for v in delta),len(delta)*denominator**2)*factor(n)
    assert exact==inclusion(z,d,scale)
    assert (exact==0)==bool(np.all(delta==0))
    opt=pairs.recurrence(z)
    integer_width=0
    for u in pairs.removals(n):
        lo,hi=opt(pairs.remaining(n,u))
        integer_width+=hi[0]-lo[0]
    opt.cache_clear()
    assert (integer_width==0)==(exact==0)
    return np.asarray([int(v)/denominator for v in delta]),exact


def flags(grades,design,level,exact=False):
    """Per-switch outer limits, preserving exact cancellation in the recorded grade lattice."""
    assert level in (1,3)
    d,n,m=[design[k] for k in ('d','n','m')]
    assert grades.shape==(d,n,m+3,5)
    values=grades[:,:,:m,:].reshape(-1,5)
    keep=design['changed']
    two=values[:,level:level+2]
    assert np.all(two[:,0]<=two[:,1])
    # Use integer differences and square their exact numerators before averaging.
    den,y=pairs.integers(grades[...,level])
    den2,t=pairs.integers(grades[...,level+1])
    scale=max(den,den2)
    dtype=object if scale>2**55 else np.int64
    low=np.asarray(y,dtype=dtype)[...,:m].reshape(-1)*(scale//den)
    high=np.asarray(t,dtype=dtype)[...,:m].reshape(-1)*(scale//den2)
    i,j=design['ids']
    lo=np.where(keep,low[i]-high[j],0).sum(1)
    hi=np.where(keep,high[i]-low[j],0).sum(1)
    limit=keep.sum(1).astype(object)*scale
    assert (lo<=hi).all() and (hi<=limit).all() and (-lo<=limit).all()
    divisor=(8*d*scale)**2
    minima=[0 if l<=0<=h else min(int(l)**2,int(h)**2) for l,h in zip(lo,hi,strict=True)]
    maxima=[max(int(l)**2,int(h)**2) for l,h in zip(lo,hi,strict=True)]
    if exact:
        return tuple(F(sum(z),len(z)*divisor)*factor(n) for z in (minima,maxima))
    return tuple(np.asarray([v/divisor for v in z]) for z in (minima,maxima))


def measure(table,grade_index,design):
    z=table[0][grade_index]
    values=z[...,0]
    long=table[-2]
    n=design['n']
    delta,var=check_point(values,long,design)
    assert np.all(abs(delta)<=design['b']+1.e-15)
    raw=delta**2
    coef=float(factor(n))
    near(raw.mean()*coef,float(var))
    limits=[]
    for level in (1,3):
        lo,hi=flags(z,design,level,exact=True)
        assert lo<=var<=hi
        limits.extend([float(lo),float(hi)])
    assert limits[2]<=limits[0]+1.e-14 and limits[3]+1.e-14>=limits[1]
    peak=float(np.max(abs(delta)))
    info=dict(variance=float(var),zero=var==0,minimum=limits[0],maximum=limits[1],
              minimum_any=limits[2],maximum_any=limits[3],
              changed=int(np.count_nonzero(delta)),peak=peak,peak_full=peak*4/n)
    if design['d']==2:
        assert n==4 and len(delta)==3
        between=(2/9)*((delta[0]+delta[1])/2)**2
        within=delta[2]**2/6
        near(float(var),within+between)
        info.update(between=float(between),within=float(within))
    return raw,info
