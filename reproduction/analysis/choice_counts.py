"""What can the histogram of paired decisions predict about a matching score?

The matching is uniform conditional on a fixed singleton. The same pairs are
used on every display. All checks precede conversion of exact values to float.
"""
from collections import defaultdict, Counter
from fractions import Fraction as F
from itertools import combinations
from math import lcm
from . import pairing_bounds as pb
from . import four_requests as switch


def matchings(active):
    """List every perfect matching on a small even set exactly once."""
    if not active:
        yield ()
        return
    i=active[0]
    for k,j in enumerate(active[1:],1):
        for rest in matchings(active[1:k]+active[k+1:]):
            yield ((i,j),)+rest


def moments(active,pair,offset,unit):
    """Expectation and variance of (offset + sum of matched edges) / unit."""
    m=len(active)
    assert m%2==0 and unit>0
    if not m:return F(offset,unit),F(0)
    if m==2:return F(offset+pair(*active),unit),F(0)
    incidence=Counter()
    total=sq=0
    for i,j in combinations(active,2):
        value=pair(i,j)
        incidence[i]+=value
        incidence[j]+=value
        total+=value
        sq+=value**2
    x=F(total,m-1)
    y=F(sq,m-1)+F(total**2+sq-sum(v*v for v in incidence.values()),(m-1)*(m-3))
    assert y>=x*x
    return (offset+x)/unit,(y-x*x)/(unit*unit)


def binary_check(active,v,h,n,scale):
    """Count mixed edges, then sample recipients on each side without replacement."""
    m=len(active)
    groups=[[v[i][k]-v[i][1-k] for i in active if h[i]==k] for k in (0,1)]
    a,b=map(len,groups)
    if not a*b or m<4:return F(0),F(0)
    first=F(a*b,m-1)
    second=F(a*b*(a-1)*(b-1),(m-1)*(m-3))+first
    averages=sum(F(sum(row),len(row)) for row in groups)
    between=(second-first**2)*averages**2
    within=F(0)
    for row in groups:
        s=len(row)
        if s>1:
            pop=F(sum(v*v for v in row),s)-F(sum(row),s)**2
            within+=pop*(s*first-second)/(s-1)
    return between/(2*n*scale)**2,within/(2*n*scale)**2


def enumerate_small(active,types,y,single,unit,mu,own,factor):
    """Group raw matching grades by type counts. Also check the predicted absolute levels."""
    groups=defaultdict(list)
    for matching in matchings(active):
        key=tuple(sorted(tuple(sorted((types[i],types[j]))) for i,j in matching))
        direct=single
        for i,j in matching:
            for t,r in enumerate(y):
                for donor in (i,j):
                    direct+=r[i][types[donor][t]]+r[j][types[donor][t]]
        groups[key].append(F(direct,unit))
    all_values=[v for row in groups.values() for v in row]
    count=len(all_values)
    avg=sum(all_values)/count
    explained=residual=F(0)
    for key,values in groups.items():
        level=sum(values)/len(values)
        expected=F((single+sum(own.values()))*factor+sum(mu[a,b]+mu[b,a] for a,b in key),unit*factor)
        assert expected==level
        explained+=len(values)*(level-avg)**2
        residual+=sum((v-level)**2 for v in values)
    return avg,explained/count,residual/count,count,len(groups)


def conditional(y,scale,z,types,short,u,limit):
    d,n=len(y),len(types)
    active=pb.remaining(n,u)
    m=len(active)
    denominator=2*n*d*scale
    single=0 if u is None else 2*sum(v[u][h[u]] for v,h in zip(y,short,strict=True))
    groups=defaultdict(list)
    for i in active:groups[types[i]].append(i)
    sizes={a:len(ids) for a,ids in groups.items()}
    # Entries are scaled to sums across displays, then to exact type means.
    f={(i,b):sum(v[i][k] for v,k in zip(y,b,strict=True)) for i in active for b in groups}
    own={i:f[i,types[i]] for i in active}
    factor=lcm(*sizes.values())
    mu={(a,b):sum(f[i,b] for i in ids)*(factor//len(ids))
        for a,ids in groups.items() for b in groups}
    # This diagonal is inaccessible as a partner. The own grade stays in own.
    for a in groups:
        if sizes[a]==1:mu[a,a]=0

    def projected(i,j):
        a,b=types[i],types[j]
        return mu[a,b]+mu[b,a]

    avg,variance=moments(active,lambda i,j:z[i][j],single,denominator)
    avg2,explained=moments(active,projected,(single+sum(own.values()))*factor,denominator*factor)
    assert avg==avg2
    raw=0
    if m>=4:
        for a,ids in groups.items():
            if len(ids)<2:continue
            available={b:sizes[b]-2*int(a==b) for b in groups}
            for b,c in combinations(groups,2):
                weight=available[b]*available[c]
                assert weight>=0
                if not weight:continue
                mean=mu[a,b]-mu[a,c]
                raw+=weight*sum((factor*(f[i,b]-f[i,c])-mean)**2 for i in ids)
    residual=F(raw,(factor*denominator)**2*(m-1)*(m-3)) if m>=4 else F(0)
    assert residual>=0 and explained>=0 and variance==residual+explained
    if d==1 and len(y[0][0])==5:
        assert (explained,residual)==binary_check(active,y[0],[v[0] for v in types],n,scale)
    count=classes=0
    if n<=limit:
        level,between,within,count,classes=enumerate_small(active,types,y,single,denominator,mu,own,factor)
        assert (level,between,within)==(avg,explained,residual)
    return (avg,explained,residual),count,classes


def split(values,long,short,limit=7):
    """Mean, explained variance and within-count variance. Average over the singleton."""
    if not __debug__:raise RuntimeError('enable assertions')
    scale,y=pb.integers(values)
    d,n,pages=len(y),len(y[0]),len(y[0][0])-3
    assert len(long)==len(short)==d and 0<=limit<=9
    for h in list(long)+list(short):
        assert len(h)==n and all(type(k) is int and 0<=k<pages for k in h)
    types=list(zip(*long,strict=True))
    z=pb.edges(y,long)
    sample=[conditional(y,scale,z,types,short,u,limit) for u in pb.removals(n)]
    level,between,residual=[sum(group)/len(sample) for group in zip(*(v[0] for v in sample),strict=True)]
    assert between+residual==switch.inclusion(z,d,scale)
    assert 0<=level<=1 and between>=0 and residual>=0
    return dict(mean=level, count=between, within=residual, total=between+residual,
                types=len(set(types)), conditions=len(sample), enumerated=sum(v[1] for v in sample),
                classes=sum(v[2] for v in sample))
