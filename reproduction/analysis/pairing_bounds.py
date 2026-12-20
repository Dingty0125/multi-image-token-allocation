"""Exact endpoints over fair pairs of requests, with a common matching across displays.

The slots and grade tables are fixed. An odd panel draws a singleton uniformly
before the matching. Each edge is oriented fairly conditional on the matching.
All optimization uses integers in twice the common binary64 denominator.
"""
from itertools import combinations
from functools import lru_cache
from fractions import Fraction
from math import isfinite

CONTROLS=('balanced','short','widen','discard')
ENDPOINTS=('lower','upper')
PARTITIONS=(((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2)))
FIXED=('H','M1','M2')


def integers(values):
    """Last three entries of each question are balanced 384, 576, 768."""
    d,n,m=len(values),len(values[0]),len(values[0][0])-3
    assert n>=1 and d in (1,2) and m>=2
    assert all(len(g)==n and all(len(row)==m+3 for row in g) for g in values)
    assert all(isfinite(x) and 0<=x<=1 for g in values for row in g for x in row)
    ratios=[[[float(x).as_integer_ratio() for x in row] for row in g] for g in values]
    scale=max(k for g in ratios for row in g for x,k in row)
    assert scale>0 and scale&(scale-1)==0
    return scale,[[[x*(scale//k) for x,k in row] for row in g] for g in ratios]


def removals(n):
    return tuple(range(n)) if n%2 else (None,)


def remaining(n,u):
    return tuple(i for i in range(n) if i!=u)


def edges(y,long):
    n=len(y[0])
    z=[[0]*n for _ in range(n)]
    for v,h in zip(y,long,strict=True):
        for i,j in combinations(range(n),2):
            term=v[i][h[i]]+v[j][h[j]]+v[i][h[j]]+v[j][h[i]]
            z[i][j]+=term
            z[j][i]+=term
    return z


def cost(z,pairs):
    return sum(z[i][j] for i,j in pairs)


def verify(z,active,result):
    assert len(result)==2 and result[0][0]<=result[1][0]
    for value,pairs in result:
        assert pairs==tuple(sorted(pairs)) and all(i<j for i,j in pairs)
        assert tuple(sorted(i for row in pairs for i in row))==active
        assert cost(z,pairs)==value


def recurrence(z):
    """A pivot's possible partners partition the perfect matchings."""
    @lru_cache(None)
    def both(active):
        if not active:return (0,()),(0,())
        i=active[0]
        low=high=None
        for k in range(1,len(active)):
            j=active[k]
            a,b=both(active[1:k]+active[k+1:])
            l=z[i][j]+a[0]
            h=z[i][j]+b[0]
            if low is None or l<low[0]:low=(l,((i,j),)+a[1])
            if high is None or h>high[0]:high=(h,((i,j),)+b[1])
        return low,high
    return both


def sorted_endpoints(v,h,active):
    """Use the prefix sums of signed self-versus-flipped differences on each side."""
    fields=[[i for i in active if h[i]==slot] for slot in (0,1)]
    counts=list(map(len,fields))
    assert sum(counts)==len(active) and sum(counts)%2==0
    baseline=2*sum(v[i][h[i]] for i in active)
    delta={i:v[i][h[i]]-v[i][1-h[i]] for i in active}
    def extreme(sign):
        # First maximize signed loss to find the lower endpoint, then minimize it.
        ranked=[sorted(u,key=lambda i:(-sign*delta[i],i)) for u in fields]
        cumulative=[0]
        for x,y in zip(*ranked):cumulative.append(cumulative[-1]+delta[x]+delta[y])
        feasible=range(counts[0]%2,min(counts)+1,2)
        k=min(feasible,key=lambda t:(-sign*cumulative[t],t))
        pairs=[tuple(sorted(row)) for row in zip(*(sorted(w[:k]) for w in ranked),strict=True)]
        for w in ranked:
            left=sorted(w[k:])
            assert len(left)%2==0
            pairs.extend(zip(left[::2],left[1::2],strict=True))
        return baseline-cumulative[k],tuple(sorted(pairs))
    return extreme(1),extreme(-1)


def enumerate_costs(z,active):
    """Independent edge-driven enumeration. Intended for an even set of at most ten."""
    if not active:
        yield 0
        return
    assert len(active)%2==0
    last=active[-1]
    for j in active[:-1]:
        for a in enumerate_costs(z,tuple(x for x in active if x!=last and x!=j)):
            yield a+z[j][last]


def profiles(y,long,short):
    """Twice the summed credits before averaging matching, singleton, requests or displays."""
    n=len(y[0])
    m=len(y[0][0])-3
    assert len(y)==len(long)==len(short)
    for row in (*long,*short):
        assert len(row)==n and all(type(k) is int and 0<=k<m for k in row)
    base,mid,wide=(sum(u[k] for v in y for u in v) for k in (-3,-2,-1))
    own=sum(v[i][j] for v,l in zip(y,long,strict=True) for i,j in enumerate(l))
    single=[sum(v[i][l[i]] for v,l in zip(y,short,strict=True)) for i in range(n)]
    q=len(removals(n))
    s=n%2
    fixed=dict(balanced=2*q*mid,short=2*q*sum(single),widen=(q-s)*(wide+base)+2*s*mid,
               discard=(q-s)*(own+base)+2*s*sum(single))
    assert tuple(fixed)==CONTROLS
    return single,own,fixed


def solve(values,long,short,audit=False):
    scale,y=integers(values)
    d=len(y)
    n=len(y[0])
    m=len(y[0][0])-3
    binary=d==1 and m==2
    single,own,fixed=profiles(y,long,short)
    z=edges(y,long)
    both=recurrence(z)
    witnesses=[]
    totals={k:0 for k in ENDPOINTS}
    for u in removals(n):
        active=remaining(n,u)
        if binary:
            result=sorted_endpoints(y[0],long[0],active)
            if audit:
                direct=both(active)
                assert [x for x,_ in result]==[x for x,_ in direct]
        else:result=both(active)
        verify(z,active,result)
        if audit and (not binary or n<=8) and len(active)<=10:
            all_values=list(enumerate_costs(z,active))
            assert min(all_values)==result[0][0] and max(all_values)==result[1][0]
        row=dict(singleton=u)
        for k,(v,pairs) in zip(ENDPOINTS,result,strict=True):
            totals[k]+=v+(0 if u is None else 2*single[u])
            if audit:row[k]=[list(t) for t in pairs]
        if audit:witnesses.append(row)
    both.cache_clear()
    q=len(removals(n))
    denominator=2*d*n*q*scale
    width=totals['upper']-totals['lower']
    assert 0<=width<=d*q*scale*(n-n%2)
    assert n>=4 or width==0
    if all(len(set(k))==1 for k in long):assert width==0
    if n==1:uniform=fixed['short']
    else:
        total=sum(z[i][j] for i,j in combinations(range(n),2))
        uniform=Fraction((q-n%2)*total,n-1)+2*(n%2)*sum(single)
        if audit:
            donor=sum(v[i][h[j]] for v,h in zip(y,long,strict=True) for i in range(n) for j in range(n) if i!=j)
            assert uniform==(q-n%2)*(own+Fraction(donor,n-1))+2*(n%2)*sum(single)
    assert totals['lower']<=uniform<=totals['upper']
    result={k:v/denominator for k,v in totals.items()}
    result.update(uniform=float(uniform/denominator),width=width/denominator)
    result.update({k:v/denominator for k,v in fixed.items()})
    gaps={k+'-'+j:(x-v)/denominator for k,x in totals.items() for j,v in fixed.items()}
    if n==4 and d==2:
        three=[cost(z,p) for p in PARTITIONS]
        assert 3*uniform==sum(three)
        assert min(three)==totals['lower'] and max(three)==totals['upper']
        result.update({k:t/denominator for k,t in zip(FIXED,three,strict=True)})
    if audit:
        assert len(witnesses)==q
        for k in ENDPOINTS:
            assert sum(cost(z,row[k])+(0 if row['singleton'] is None else 2*single[row['singleton']])
                       for row in witnesses)==totals[k]
    return result,gaps,witnesses
