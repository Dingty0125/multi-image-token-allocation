"""Exact certificates for free farthest-first completions on rectangular unit grids."""
from fractions import Fraction
from itertools import combinations
from math import comb
import json


def sq(w,i,j):
    a,b=divmod(i,w)
    x,y=divmod(j,w)
    return (a-x)**2+(b-y)**2


def center(h,w):
    return min(range(h*w),key=lambda j:((2*(j//w)+1-h)**2+(2*(j%w)+1-w)**2,j))


def radius2(w,n,sites):
    return max(min(sq(w,i,j) for j in sites) for i in range(n))


def history(h,w,permutation=None):
    """Check all greedy steps, grouping sites by their nearest squared distances."""
    n=h*w
    assert n>1
    if permutation is not None:assert sorted(permutation)==list(range(n))
    # Layers are sets of sites with equal distance to their nearest selected site.
    layers={n*n:set(range(n))}
    p=[]
    first=None
    previous=None
    for k in range(1,n+1):
        furthest=layers[max(layers)]
        if not p:j=center(h,w)
        elif permutation is None:j=min(furthest)
        else:j=permutation[k-1]
        assert j in furthest
        if permutation is not None:assert j==permutation[k-1]
        p.append(j)
        updated={}
        for d2,cells in layers.items():
            for i in cells:
                r=min(d2,sq(w,i,j))
                updated.setdefault(r,set()).add(i)
        layers=updated
        assert layers[0]==set(p)
        if max(layers)==1 and first is None:
            first=k
            if previous is not None:assert previous['radius2']>1
            before=previous
        if first:
            assert set(layers)==({0,1} if k<n else {0})
            assert len(layers.get(1,[]))==n-k
        previous=dict(radius2=max(layers),sites=sorted(layers[max(layers)]))
    assert first is not None and first<n
    return tuple(p),first,before


def bounds(weights,fixed,k):
    """Sharp sums and exact uniform mean. Integer or rational weights may have either sign."""
    n=len(weights)
    given=frozenset(fixed)
    t=len(given)
    assert 0<t<=k<=n and t==len(fixed) and given<=set(range(n))
    a=sum(weights[j] for j in given)
    b=sorted(weights[j] for j in range(n) if j not in given)
    return (a+sum(b[:k-t]),a+sum(b[n-k:]),a+sum(b)*(Fraction(k-t,n-t) if t<n else 0))


def tiny():
    grids=[(1,2),(1,3),(2,2),(2,3),(3,3)]
    prefixes=pairs=0
    for h,w in grids:
        n=h*w
        weights=[(7*j+2)%5-2 for j in range(n)]
        for t in range(1,n):
            for fixed in combinations(range(n),t):
                if radius2(w,n,fixed)!=1:continue
                prefixes+=1
                residual=sorted(set(range(n))-set(fixed))
                lo=sorted(residual,key=lambda i:weights[i])
                hi=lo[::-1]
                for k in range(t,n+1):
                    vals=[]
                    for a in combinations(residual,k-t):
                        chosen=fixed+a
                        hist=sorted(min(sq(w,i,j) for j in chosen) for i in range(n))
                        assert hist==[0]*k+[1]*(n-k)
                        vals.append(sum(weights[j] for j in chosen))
                    assert len(vals)==comb(n-t,k-t)
                    high,low=max(vals),min(vals)
                    assert [sum(weights[i] for i in fixed+tuple(order[:k-t])) for order in (lo,hi)]==[low,high]
                    assert bounds(weights,fixed,k)==(low,high,Fraction(sum(vals),len(vals)))
                    pairs+=len(vals)
    assert (prefixes,pairs)==(346,5128)
    return dict(grids=len(grids),prefixes=prefixes,pairs=pairs)


def certificate(h,w,sizes):
    n=h*w
    rank,t,prev=history(h,w)
    u=rank[t:]
    assert tuple(sorted(u))==u
    assert radius2(w,n,rank[:t-1])==prev['radius2']>1 and radius2(w,n,rank[:t])==1
    # A second legal continuation differs at every nontrivial proper suffix length.
    assert history(h,w,rank[:t]+u[::-1])[1:]==(t,prev)
    a,b,c=(divmod(j,w) for j in rank[:3])
    det=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    assert det and h%4==w%4==0
    tile={(0,1),(1,3),(2,0),(3,2)}
    cover=[i for i in range(n) if (i//w%4,i%w%4) in tile]
    assert radius2(w,n,cover)==1 and len(cover)==n//4<t
    table={}
    for k in sizes:
        assert t<=k<=n
        table[str(k)]=dict(masks=comb(n-t,k-t),max_replaced=min(k-t,n-k),
                           zeros=k,ones=n-k,free=k-t)
    return dict(grid=[h,w],prefix=t,residual=len(u),before=prev,anchors=rank[:3],
                determinant=det,tiled_cover=len(cover),prefix_end=rank[t-1],sizes=table)


def report():
    c=certificate(24,16,[123,192,336,384])
    d=certificate(32,24,[384,480,672,768])
    assert (c['prefix'],d['prefix'])==(123,247)
    return dict(cord=c,documents=d,exhaustive=tiny())


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    print(json.dumps(report(),indent=2))
