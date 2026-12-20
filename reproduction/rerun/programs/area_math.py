"""Finite summaries for reassigning existing area masks and uniform common completions."""
from collections import Counter,defaultdict
from math import fsum,comb,sqrt,isclose
from fractions import Fraction
import numpy as np


def intersections(row):
    """Use integer coordinate numerators and common denominator w*h*28*28 for pixel-scaled areas."""
    w,h=row['size']
    a,b,c,d=row['rect']
    assert all(type(i) is int for i in (w,h,a,b,c,d))
    assert w>0 and h>0 and 0<=a<c<=448 and 0<=b<d<=672
    def ends(x,dim,left,right):
        assert all(int(v)==v for v in x)
        return [left*dim+(right-left)*min(dim,max(0,int(v))) for v in (min(x),max(x))]
    numerators=[0]*384
    total=0
    for quad in row['boxes']:
        xs,ys=zip(*quad)
        l,r=ends(xs,w,a,c)
        u,v=ends(ys,h,b,d)
        total+=(r-l)*(v-u)
        for col in range(16):
            dx=min(r,(col+1)*28*w)-max(l,col*28*w)
            if dx<=0:continue
            for y in range(24):
                dy=min(v,(y+1)*28*h)-max(u,y*28*h)
                if dy>0:numerators[16*y+col]+=dx*dy
    assert sum(numerators)==total>0
    return numerators,w*h*28*28


def exchange(area,masks,extent=None):
    """One ordered score per pair. Each eligible target, including larger groups, has equal total weight."""
    n,d=area.shape
    assert n>=2 and masks.shape==(n,d)
    assert np.isfinite(area).all() and np.all(area>=0) and np.allclose(area.sum(1),1,rtol=0,atol=1e-12)
    assert np.all((masks==0)|(masks==1)) and np.ptp(masks.sum(1))==0
    scores=area@masks.T
    assert scores.shape==(n,n) and np.allclose(scores.diagonal(),(area*masks).sum(1),rtol=0,atol=1e-12)
    by=defaultdict(list)
    labels=[0]*n if extent is None else extent
    assert len(labels)==n
    for i,k in enumerate(labels):by[k].append(i)
    sizes=Counter(len(r) for r in by.values())
    keep=n-sizes[1]
    assert sum(m*r for m,r in sizes.items())==n
    meta=dict(images=n,eligible=keep,excluded=sizes[1],groups=len(by),eligible_groups=len(by)-sizes[1],
              sizes={str(k):v for k,v in sorted(sizes.items())},
              donor_pairs=sum(k*(k-1)*v for k,v in sizes.items()))
    if not keep:return dict(**meta,values=None)
    own=[];foreign=[]
    for ix in by.values():
        if len(ix)<2:continue
        mat=scores[np.ix_(ix,ix)]
        count=len(ix)
        diagonal=mat.diagonal()
        off=mat[~np.eye(count,dtype=bool)].reshape(count,count-1)
        direct=fsum(off.ravel())
        alternative=fsum(area[ix].sum(0)*masks[ix].sum(0))-fsum(diagonal)
        assert isclose(direct,alternative,rel_tol=1e-12,abs_tol=1e-10)
        a=off.mean(1)
        assert np.allclose(a,((area[ix]@masks[ix].sum(0))-diagonal)/(count-1),rtol=0,atol=1e-12)
        own.extend(diagonal)
        foreign.extend(a)
    assert len(own)==len(foreign)==keep
    o=fsum(own)/keep
    d=fsum(foreign)/keep
    assert abs(fsum(u-v for u,v in zip(own,foreign,strict=True))/keep-(o-d))<1e-12
    return dict(**meta,values=dict(own=o,donor=d,gap=o-d))


def matched(area,candidates,extent=None):
    raw={k:exchange(area,m,extent) for k,m in candidates.items()}
    base=raw['G']
    out={}
    keys=('G','J')
    for name,r in raw.items():
        assert all(r[k]==v for k,v in base.items() if k!='values')
        s=r['values']
        if s is None:continue
        if name in keys:assert abs(s['gap'])<1.e-12
        s['marginal']=s['donor']-base['values']['own']
        s['over_G']=s['own']-base['values']['own']
        assert abs(s['over_G']-s['gap']-s['marginal'])<1.e-12
        out[name]=s
    return {**{k:v for k,v in base.items() if k!='values'},'results':out or None}


def moments(values,m):
    """Mean and variance of the sum of m distinct entries drawn uniformly."""
    n=len(values)
    assert 0<=m<=n and n>1
    mu=fsum(values)/n
    var=m*(n-m)*fsum((x-mu)**2 for x in values)/(n*(n-1))
    return m*mu,var


def common_rectangle(area,unused,m):
    n,k=area.shape
    assert n>0 and len(unused)==len(set(unused)) and set(unused)<=set(range(k))
    assert np.all(area>=0) and np.allclose(area.sum(1),1,rtol=0,atol=1e-12)
    b=area[:,unused]
    size=b.shape[1]
    zero=int(np.count_nonzero(~(b>0).any(0)))
    fixed=fsum(area[:,sorted(set(range(k))-set(unused))].ravel())/n
    average=[fsum(row)/n for row in b.T]
    mu,var=moments(average,m)
    parts=[moments(v,m) for v in b]
    independent=fsum(v[1] for v in parts)/(n*n)
    expected=fixed+mu
    assert abs(mu-fsum(v[0] for v in parts)/n)<1.e-12
    assert abs(expected-fixed-(1-fixed)*m/size)<1.e-12
    zero_G=bool((b[:,:m]==0).all())
    ways=comb(size,m)
    count=comb(zero,m)
    tail=None
    if zero_G:
        assert count>0
        tail=float(Fraction(count,ways))
    return dict(remaining=size,added=m,zero_sites=zero,zero_additions_G=zero_G,
                G_positive_images=int((b[:,:m]>0).any(1).sum()),all_masks=ways,
                zero_masks=count,fraction_equal_G=tail,expected=expected,fixed=fixed,
                common_sd=sqrt(var),independent_sd=sqrt(independent))
