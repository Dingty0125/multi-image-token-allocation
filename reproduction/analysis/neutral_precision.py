"""Exact comparison of centered, standardized whole-component bootstrap deviations.

The common sample-variance factor D*(D-1) cancels while ranking resamples.
Use arbitrary integers for squares and sums, even for the ANLS family.
"""
from fractions import Fraction as F
from math import lcm, sqrt
import numpy as np


def rational_text(x):
    """Use a hexadecimal ratio only beyond the interpreter's decimal conversion limit."""
    try:return str(x)
    except ValueError:
        return f"{x.numerator:#x}/{x.denominator:#x}"


def exact(x):
    """Normalized edit credit has a bounded integer denominator, checked at reconstruction."""
    if isinstance(x,F):return x
    a=F(float(x)).limit_denominator(100000)
    assert abs(float(x)-float(a))<=2.e-13
    return a


def exact_terms(row):
    b,m,c,r,o=row
    def kept(x):return max(F(),min(o,x)-b)
    i,j,h=map(kept,(m,c,r))
    return (r-o,m-c,m-r,r-c,i-j,i-h,h-j)


def exact_outer(z,flags,group,literal):
    """Find exact relaxed boundaries before printing fractional credit in points."""
    from collections import Counter
    from itertools import product
    sizes=Counter(group)
    sums=[[F(),F()] for _ in range(7)]
    for row,marked,k in zip(z,flags,group,strict=True):
        values=list(map(exact,row))
        vertices={F(),F(1)}
        if not literal:vertices.update(x for x,b in zip(values,marked,strict=True) if not b)
        trials=product(*(vertices if f else (v,) for v,f in zip(values,marked,strict=True)))
        for j,t in enumerate(zip(*(exact_terms(r) for r in trials),strict=True)):
            sums[j][0]+=min(t)/sizes[k]
            sums[j][1]+=max(t)/sizes[k]
    return [[100*v/len(sizes) for v in x] for x in sums]


def groups(z,group):
    """Form rational contrasts before averaging within each component."""
    data=[[] for _ in range(len(set(group)))]
    for row,k in zip(z,group,strict=True):
        data[k].append(exact_terms(map(exact,row)))
    assert all(data)
    return np.array([[100*sum(t)/len(rows) for t in zip(*rows,strict=True)] for rows in data],dtype=object)


def counts(size,draws,seed):
    """Each row gives component multiplicities for one paired resample."""
    assert 1<size<2**15
    rng=np.random.Generator(np.random.PCG64(seed))
    hist=np.empty((draws,size),dtype=np.int16)
    for a in range(0,draws,1000):
        n=min(draws-a,1000)
        ix=rng.integers(0,size,(n,size))
        hist[a:a+n]=np.bincount((ix+size*np.arange(n)[:,None]).ravel(),
                                 minlength=n*size).reshape(n,size)
    assert (hist.sum(axis=1)==size).all() and (hist>=0).all()
    return hist


def integer_dot(hist,values):
    """Exact even with large common denominators. Bound each limb sum below 2^62."""
    n=len(values)
    width=62-n.bit_length()
    mask=2**width-1
    result=[0]*len(hist)
    length=max(abs(v).bit_length() for v in values)
    for shift in range(0,length,width):
        piece=np.array([((abs(v)>>shift)&mask)*(1 if v>=0 else -1) for v in values],dtype=np.int64)
        part=(hist@piece).tolist()
        result=[s+(x<<shift) for s,x in zip(result,part,strict=True)]
    return result


def endpoints(center,sq):
    """Resolve the sign of a near-zero endpoint from center^2 minus squared radius."""
    wide=float(abs(center))+sqrt(float(sq))
    small=float(center*center-sq)/wide if wide else 0.
    a,b=(small,wide) if center>=0 else (-wide,-small)
    # Even if the floating-point rendering underflows, the sign decision is separate.
    if a>0:assert center>0 and center*center>sq
    if b<0:assert center<0 and center*center>sq
    return (a or 0.),(b or 0.)


def simultaneous(table,draws=100000,order=95001,seed=261492):
    """Rank exact squared maxima. Round only the numerical output of each interval."""
    table=np.asarray(table,dtype=object)
    n,d=table.shape
    assert 1<n and d>0 and 1<order<=draws
    hist=counts(n,draws,seed)
    D=draws*(draws-1)
    variances=[]
    centers=[]
    upper=[0]*draws
    lower=[1]*draws
    for col in table.T:
        xs=list(map(exact,col))
        center=sum(xs)/n
        centers.append(center)
        if min(xs)==max(xs):
            variances.append(F())
            continue
        common=lcm(*(x.denominator for x in xs))
        w=[int(x*common) for x in xs]
        total=sum(w)
        dev=[s-total for s in integer_dot(hist,w)]
        squares=[x*x for x in dev]
        v=draws*sum(squares)-sum(dev)**2
        assert v>0
        variances.append(F(v,D*(n*common)**2))
        for j,x in enumerate(squares):
            if x*lower[j]>upper[j]*v:
                upper[j],lower[j]=x,v
    live=sum(int(v>0) for v in variances)
    critical=None
    if live:
        # The common factor D is restored after selecting the requested order statistic.
        ratios=sorted(F(x,v) for x,v in zip(upper,lower,strict=True))
        sq=D*ratios[order-1]
        critical=sqrt(float(sq))
    out=[]
    for center,v in zip(centers,variances,strict=True):
        value=dict(value=float(center),se=None,low=None,high=None,bootstrap_direction=None)
        if v:
            margin=center*center-sq*v
            signed=(int(center>0)-int(center<0)) if margin>0 else 0
            a,b=endpoints(center,sq*v)
            value.update(se=sqrt(float(v)),low=a,high=b,bootstrap_direction=signed)
            exact_left_zero=(center>=0 and margin==0)
            exact_right_zero=(center<=0 and margin==0)
            if (a==0 and not exact_left_zero) or (b==0 and not exact_right_zero):
                value["underflow"]=dict(center=rational_text(center),radius_squared=rational_text(sq*v))
        out.append(value)
    return out,dict(seed=seed,draws=draws,order=order,components=n,
                    contrasts=d,calibrated=live,critical=critical)
