"""After the fixed visibility study, check the effect of simulated quantiles.

The observed family does not change. All computations here condition on
the measured pairs and on both inspections. Run with --full for the new
6.4 million resamples or use the supplied batch summary for a fast check.
"""
from collections import Counter
from decimal import Decimal, localcontext, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
from math import isqrt
from hashlib import sha256
import argparse
import json
import numpy as np

from .photo_pool import law
from .visibility import (inputs, ROOT, TAGS, TERMS, SIZES, DRAWS, ORDER_STAT,
                         cues, simultaneous)

SEED=261497
BATCHES=64
DATA=ROOT/"visibility"
SAVED=DATA/"integration.json"
NAMES=tuple(t+"_"+k for t in TAGS for k in TERMS[:2])+tuple("pool_"+k for k in TERMS)


def grouped():
    obs=json.loads((DATA/"observations.json").read_bytes())["panels"]
    source=inputs()
    grouped={}
    for tag in TAGS:
        n=SIZES[tag][0]
        a=np.zeros((n,len(TERMS),3),dtype=np.int64)
        for c in cues(tag,source[tag],obs[tag]):
            if "both" in c["masks"]:
                a[c["group"]]+=[[c["both"][t+j] for j in ("","_lo","_hi")] for t in TERMS]
        assert abs(a).max()<=8
        grouped[tag]=a
    return grouped


def columns(panels):
    return np.concatenate([*[panels[t][:2] for t in TAGS],sum(panels.values())],axis=0)


def exact(group):
    """Squared thresholds, denominators and exact tails under each marginal law."""
    stats={}
    for label in NAMES:
        t,key=label.split("_")
        j=TERMS.index(key)
        sample=[a[:,j,0].tolist() for k,a in group.items() if k==t or t=="pool"]
        center=sum(map(sum,sample))
        var=sum(sum(z*z for z in a)-F(sum(a)**2,len(a)) for a in sample)
        assert var>0 and center
        dist=law([Counter(x) for x in sample])
        total=sum(dist.values())
        assert sum(k*v for k,v in dist.items())==center*total
        assert sum((k-center)**2*v for k,v in dist.items())==var*total
        spec=F(center**2)/var
        stats[label]=(center,var,spec,dist,total)
    assert stats["familiar_QQ"][1:3]==(F(1152,17),F(17,2))
    intervals={}
    for label,(center,var,spec,_,_) in stats.items():
        margins={}
        for other,(at,v,_,dist,total) in stats.items():
            threshold=spec*v
            mx=isqrt((threshold.numerator-1)//threshold.denominator)
            tail=sum(w for m,w in dist.items() if abs(m-at)>mx)
            margins[other]=F(tail,total)
        lo=max(F(0),1-sum(margins.values()))
        hi=1-max(margins.values())
        intervals[label]=dict(x=center,var=str(var),threshold=str(spec),
                              strict_lower=int(lo*10**9),strict_upper=-int((-hi*10**9)//1),
                              strict_decision=1 if lo>=F(19,20) else -1 if hi<F(19,20) else 0)
    return intervals


def pack(a):
    """Store up to four shifted counts in a word. Whole sums never carry between fields."""
    n,d=a.shape
    assert n<=226 and d==7 and abs(a).max()<=8 and 16*n<4096
    shift=np.arange(d,dtype=np.int64)%4*12
    z=(a+8)<<shift
    return z[:,:4].sum(1),z[:,4:].sum(1),shift


def integrate(a,rng):
    n,d=a.shape
    low,high,shift=pack(a)
    out=np.empty((d,DRAWS),dtype=np.int64)
    for start in range(0,DRAWS,1000):
        ix=rng.integers(0,n,size=(1000,n),dtype=np.int64)
        l=low[ix].sum(axis=1)
        h=high[ix].sum(axis=1)
        totals=np.stack([l]*4+[h]*3)
        batch=((totals>>shift[:,None])&4095)-8*n
        if start==0:
            assert np.array_equal(batch.T,a[ix].sum(axis=1))
        out[:,start:start+1000]=batch
    return out


def compare_max(dev,variances,thresholds):
    """Count the strict and inclusive events. Avoid floating-point threshold comparison."""
    counts=np.zeros((len(thresholds),2),dtype=np.int64)
    caps={}
    for i,s in enumerate(thresholds):
        for j,inclusive in enumerate((False,True)):
            bound=tuple(isqrt((x.numerator-int(not inclusive))//x.denominator) for x in (s*v for v in variances))
            if bound not in caps:
                caps[bound]=int((dev<=np.array(bound)[:,None]).all(axis=0).sum())
            counts[i,j]=caps[bound]
    return counts


def block(group,stats,rng):
    measured=columns({k:a.sum(axis=0) for k,a in group.items()})
    draws=columns({k:integrate(group[k][:,:,0],rng) for k in TAGS})
    terms=[]
    for name,(x,lo,hi),values in zip(NAMES,measured.tolist(),draws,strict=True):
        assert x==stats[name]["x"]
        terms.append((name,x,values,lo,hi))
    test=simultaneous(terms,ORDER_STAT)
    assert test["active"]==15
    v=[F(stats[k]["var"]) for k in NAMES]
    q=[F(stats[k]["threshold"]) for k in NAMES]
    counts=compare_max(abs(draws-measured[:,0,None]),v,q)
    return dict(counts=counts.tolist(),choice=[test["terms"][k]["direction"] for k in NAMES],
                square=test["critical_sq"],variances=[test["terms"][k]["variance"] for k in NAMES],
                sha256=sha256(draws.astype("<i8").tobytes()).hexdigest())


def confidence(hits,n):
    """Outward-in-nanounits binomial relative entropy limits. Two tails in 30 comparisons."""
    assert 0<=hits<=n and n>0
    units=10**9
    with localcontext() as ctx:
        ctx.prec=60
        rate=Decimal(hits)/Decimal(n)
        limit=Decimal(6000).ln()
        def inside(q):
            value=Decimal(0)
            if hits:value+=hits*(rate/q).ln()
            if hits<n:value+=(n-hits)*((1-rate)/(1-q)).ln()
            return value<=limit
        def outside(q,mode):
            if q==rate:return int(q*units)
            safe=rate
            for _ in range(62):
                mid=(safe+q)/2
                if inside(mid):safe=mid
                else:q=mid
            return int((q*units).to_integral_value(rounding=mode))
        lo=outside(Decimal(0),ROUND_FLOOR)
        hi=outside(Decimal(1),ROUND_CEILING)
        assert lo*n<=hits*units<=hi*n
        return [lo,hi]


def report(stats,records,group):
    assert len(records)==BATCHES and len({r["sha256"] for r in records})==BATCHES
    total=DRAWS*BATCHES
    samples=np.array([r["counts"] for r in records],dtype=np.int64)
    signs=np.array([r["choice"] for r in records],dtype=np.int64)
    assert samples.shape==(BATCHES,len(NAMES),2)
    assert np.all(samples>=0) and np.all(samples<=DRAWS) and np.all(samples[:,:,0]<=samples[:,:,1])
    assert signs.shape==samples.shape[:2]
    marked=columns({k:a.sum(axis=0) for k,a in group.items()})
    for r in records:
        for (x,lo,hi),v,c in zip(marked.tolist(),r["variances"],r["choice"],strict=True):
            assert c==((lo>0)-(hi<0))*(x*x>F(v)*F(r["square"]))
    merged=samples.sum(0)
    lines={}
    for i,key in enumerate(NAMES):
        qty,lo,hi=marked[i].tolist()
        assert qty==stats[key]["x"]
        sign=(lo>0)-(hi<0)
        count1,count2=merged[i].tolist()
        low,high=confidence(count1,total)
        inc=confidence(count2,total)
        success=int((signs[:,i]*qty>0).sum())
        lines[key]={**stats[key],"passes":success,"strict":count1,"inclusive":count2,
                    "limits":[low,high],"inc_limits":inc,
                    "limit_excludes":1 if low>=950_000_000 else -1 if high<950_000_000 else 0,
                    "limit_sign":sign if low>=950_000_000 else 0}
    joint=int((signs[:,:4]==np.array([-1,1,-1,1])).all(axis=1).sum())
    return dict(seed=SEED,total=total,batches=len(records),size=DRAWS,order=ORDER_STAT,
                units=10**9,joint_pass=joint,by_term=lines,
                summary_sha256=sha256(json.dumps(records,sort_keys=True,separators=(",",":")).encode()).hexdigest())


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full",action="store_true",help="regenerate all 64 independent integration batches")
    args=p.parse_args()
    g=grouped()
    s=exact(g)
    saved=json.loads(SAVED.read_bytes())
    if args.full:
        rng=np.random.Generator(np.random.PCG64(SEED))
        for i in range(BATCHES):
            assert block(g,s,rng)==saved[i],i
    print(json.dumps(report(s,saved,g),indent=2,sort_keys=True))


if __name__=="__main__":
    main()
