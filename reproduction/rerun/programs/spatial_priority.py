"""Deterministic, nested coverage order. No loaded model, image features or question."""
from functools import lru_cache
from mass_design import design

@lru_cache(None)
def order(h,w,t=1):
    assert h>0 and w>0 and t>=1
    pos=[divmod(j,w) for j in range(h*w)]
    pending=set(range(len(pos)))
    distance=[(2*y-h+1)**2+(2*x-w+1)**2 for y,x in pos]
    a=min(pending,key=lambda i:(distance[i],i))
    distance=[10**9]*len(pos)
    ranks=[]
    while pending:
        pending.remove(a)
        y,x=pos[a]
        ranks.extend(tile*h*w+a for tile in range(t))
        for j in pending:
            q,p=pos[j]
            distance[j]=min(distance[j],(y-q)**2+(x-p)**2)
        if pending:a=max(pending,key=lambda i:(distance[i],-i))
    assert sorted(ranks)==list(range(h*w*t))
    return tuple(ranks)
def choose(h,w,t):
    a=order(h,w,t);m=len(a)
    r=[list(a),[m+v for v in a]]
    return design(r),[sorted(x[:288]) for x in r]
