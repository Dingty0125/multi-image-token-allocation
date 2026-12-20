"""Compare overall M-C with recovery on the 56 distinct, measured saliency settings."""
from collections import Counter
from itertools import product
import json
import numpy as np

from .recovery_scales import retrieve
from .rate_limits import RATES, lookup
from .recovery_across import BASES, SIZES, TRIALS, SEED

MEASURES = ("all", "gain", "rest")


def signs(a,h):
    if abs(a)<1e-13 or abs(h)<1e-13:
        return "zero"
    if a>0 and h<0:
        return "M_to_C"
    if a<0 and h>0:
        return "C_to_M"
    return "M_twice" if a>0 else "C_twice"


def readings(x):
    """Last index in B M C O order. No conditioning on mean success."""
    b,m,c,o=np.moveaxis(x,-1,0)
    h=np.maximum(0,np.minimum(m,o)-b)-np.maximum(0,np.minimum(c,o)-b)
    return np.stack([m-c,h,m-c-h],axis=-1)


def limits(x,free,maximum):
    """One optimizing assignment per quantity for any fixed set of released calls."""
    assert x.shape==free.shape and free.dtype==bool
    z=x.copy()
    for i,val in [(1,int(maximum)),(2,int(not maximum))]:
        z[...,i]=np.where(free[...,i],val,z[...,i])
    # M and C move the same way for all three. The choice of gain set can differ.
    positive=z[...,1]>=z[...,2]
    expand=positive if maximum else ~positive
    result=[readings(z)[...,0]]
    for i,use in [(1,expand),(2,~expand)]:
        trial=z.copy()
        trial[...,0]=np.where(free[...,0],~use,z[...,0])
        trial[...,3]=np.where(free[...,3],use,z[...,3])
        assert np.array_equal(trial[~free],x[~free])
        result.append(readings(trial)[...,i])
    return np.stack(result,axis=-1)


def grouped(x,g,n):
    """Average all records within one resampling unit."""
    assert x.ndim==2 and x.shape[0]==g.shape[0] and g.ndim==1
    counts=np.bincount(g)
    assert len(counts)==n and np.all(counts>0)
    return np.column_stack([np.bincount(g,weights=q)/counts for q in x.T])


def block(base,n,field):
    sums={}
    rows={}
    anchor=None
    for model in ("3","7"):
        key=base+model
        source=retrieve(key)
        items=source["examples"]
        ix=np.array([v["group"] for v in items])
        identity=[(v["group"],v["slot"],v["annotated"]) for v in items]
        if anchor is None:
            anchor=identity
        assert anchor==identity and source["groups"]==n
        for rate in RATES:
            def matrix(label):
                return np.array([[v[label][lookup(rate,t,v["slot"])] for t in "BMCO"] for v in items])
            x=matrix(field).astype(float)
            free=(matrix("cap")|matrix("tie")).astype(bool)
            point=grouped(readings(x),ix,n)
            low=grouped(limits(x,free,False),ix,n).mean(0)
            high=grouped(limits(x,free,True),ix,n).mean(0)
            assert np.all(low<=point.mean(0)+1.e-12) and np.all(point.mean(0)<=high+1.e-12)
            name=key+"."+rate
            rows[name]=dict(groups=n,requests=len(ix),flags=int(free.sum()),
                    net_O_B=float(grouped(x[:,[3]]-x[:,[0]],ix,n).mean()))
            for j,term in enumerate(MEASURES):
                sums[name+"."+term]=point[:,j]
                rows[name][term]=dict(flag_min=float(low[j]),flag_max=float(high[j]))
    return sums,rows


def classify(row):
    a,h=row["all"],row["gain"]
    observed=signs(a["estimate"],h["estimate"])
    def strong(k1,k2):
        if observed=="M_to_C":
            return a[k1] is not None and h[k2] is not None and a[k1]>1.e-13 and h[k2]<-1.e-13
        if observed=="C_to_M":
            return a[k2] is not None and h[k1] is not None and a[k2]<-1.e-13 and h[k1]>1.e-13
        return False
    return dict(direction=observed,preserved=strong("flag_min","flag_max"),separated=strong("low","high"))


def report(field):
    assert field in ("score","exact") and TRIALS==100000
    maxima=np.zeros(TRIALS)
    output={}
    total=0
    for base,n,seed in zip(BASES,SIZES,np.random.SeedSequence(SEED).spawn(4),strict=True):
        sums,rows=block(base,n,field)
        v=np.column_stack(list(sums.values()))
        avg=v.mean(0)
        norm=np.linalg.norm(v-avg,axis=0)
        active=np.ptp(v,axis=0)>1e-14
        total+=int(active.sum())
        rng=np.random.Generator(np.random.PCG64(seed))
        for i in range(0,TRIALS,1000):
            draw=rng.integers(n,size=(1000,n))+n*np.arange(1000)[:,None]
            counts=np.bincount(draw.ravel(),minlength=1000*n).reshape(1000,n)
            scores=np.abs((counts-1.)@v)
            top=(scores[:,active]/norm[active]).max(1)
            maxima[i:i+1000]=np.maximum(maxima[i:i+1000],top)
        for j,label in enumerate(sums):
            name,term=label.rsplit(".",1)
            rows[name][term].update(estimate=float(avg[j]),sd=float(norm[j]/n) if active[j] else None)
        output.update(rows)
    assert len(output)==56
    critical=float(np.quantile(maxima,.95,method="inverted_cdf"))
    for row in output.values():
        for h in MEASURES:
            t=row[h]
            if t["sd"] is None:
                t.update(low=None,high=None)
            else:
                t.update(low=t["estimate"]-critical*t["sd"],high=t["estimate"]+critical*t["sd"])
        row.update(classify(row))
    def tally(rows):
        def positive(k):
            return sum(t["rest"][k] is not None and t["rest"][k]>1.e-13 for t in rows)
        return dict(choices=len(rows),directions=dict(Counter(t["direction"] for t in rows)),
                    positive_joint=sum(t["net_O_B"]>1.e-13 for t in rows),
                    preserved=sum(t["preserved"] for t in rows),separated=sum(t["separated"] for t in rows),
                    positive_rest=positive("estimate"),positive_rest_bound=positive("low"),
                    positive_rest_min=positive("flag_min"))
    return dict(critical=critical,draws=TRIALS,seed=SEED,active=total,
        summary=tally(list(output.values())),
        panels={b:tally([v for k,v in output.items() if k.startswith(b)]) for b in BASES},
        records=output)


def both():
    doc={f:report(f) for f in ("score","exact")}
    a,b=[set(k for k,t in doc[f]["records"].items() if t["direction"] in ("M_to_C","C_to_M")) for f in ("score","exact")]
    doc["overlap"]={"both":sorted(a&b),"score_only":sorted(a-b),"exact_only":sorted(b-a)}
    return doc


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    print(json.dumps(both(),indent=2,allow_nan=False))
