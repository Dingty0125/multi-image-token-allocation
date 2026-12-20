"""Which readings maximize a score under every allowed binary regrading?"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product


LABEL = tuple(f"{i:03b}" for i in range(8))


@lru_cache(maxsize=512)
def worst(scores,flags):
    """A lower line in a-1 for each ordered comparison, valid for all a >= 1."""
    assert len(scores)==len(flags)==8
    assert set(scores+flags)<={0,1}
    allowed=[(0,1) if mark else (v,) for v,mark in zip(scores,flags,strict=True)]
    vectors=tuple((y,(1-y[0])*y[7]) for y in product(*allowed))
    return tuple(min((y[u]-y[v],(y[u]-y[v])*g) for y,g in vectors)
                 for u in range(8) for v in range(8))


def intersect(rows):
    """Each row x,y requires x + (a-1)y >= 0. Retain ties and a >= 1."""
    low=F(0)
    high=None
    for x,y in rows:
        if not y:
            if x<0:return None
        elif y>0:
            low=max(low,F(-x,y))
        else:
            bound=F(-x,y)
            high=bound if high is None else min(high,bound)
    if high is not None and high<low:
        return None
    return [str(1+low),None if high is None else str(1+high)]


def sum_lines(records):
    """Inputs are (eight scores, eight flags), equally weighted by request."""
    freq=Counter(records)
    if not freq:raise ValueError("empty panel")
    coeff=[[0,0] for _ in range(64)]
    for (scores,flags),n in freq.items():
        for pair,(x,y) in zip(coeff,worst(scores,flags),strict=True):
            pair[0]+=n*x
            pair[1]+=n*y
    return {a:{b:coeff[8*i+j] for j,b in enumerate(LABEL)}
            for i,a in enumerate(LABEL)}


def safe(lines):
    answer={}
    for u,values in lines.items():
        interval=intersect(values.values())
        if interval is not None:answer[u]=interval
    return answer


def sensitivity(records,baseline):
    lines=sum_lines(records)
    for arm,stats in baseline["arms"].items():
        for lhs,rhs,sign,idx in (("101",arm,1,1),(arm,"101",-1,2)):
            x,y=lines[lhs][rhs]
            assert x==sign*stats["all"][idx]
            assert x+2*y==sign*stats["triple"][idx]
            assert y==sign*stats["gains"][idx]
    stable=safe(lines)
    for k,(lo,hi) in stable.items():
        a,b=baseline["envelope"][k]
        assert F(a)<=F(lo) and (b is None or (hi is not None and F(hi)<=F(b)))
    return dict(universal=stable,lower_lines=lines)
