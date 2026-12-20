"""Extrema of a gain contribution under shared monotone grading and flagged actions."""
from collections import Counter
from fractions import Fraction as F
import json
import numpy as np
from . import rate_limits as marks
from . import recovery_across as s

MODES={'fixed':(),'caps':('cap',),'first':('cap','tie')}


def extreme(x,free,upper):
    """A single maximizing or minimizing grade assignment works at every threshold."""
    assert x.shape[-1]==4 and x.shape==free.shape and free.dtype==bool
    assert np.all((x>=0)&(x<=1))
    # A gain pays the signed length of the overlap of (B,O] with the interval between M and C.
    # First move M and C in the required directions. Then expand or contract (B,O].
    res=x.copy()
    res[...,1]=np.where(free[...,1],int(upper),x[...,1])
    res[...,2]=np.where(free[...,2],int(not upper),x[...,2])
    expand=(res[...,1]>=res[...,2]) if upper else (res[...,1]<=res[...,2])
    res[...,0]=np.where(free[...,0],~expand,x[...,0])
    res[...,3]=np.where(free[...,3],expand,x[...,3])
    assert np.array_equal(res[~free],x[~free])
    return res


def restrict(values,mask,weights,upper):
    # High minus low. Calls are distinct across the two widths.
    a=extreme(values[0],mask[0],not upper)
    b=extreme(values[1],mask[1],upper)
    j=s.threshold(np.stack([a,b]),weights)
    return j['integral'],j['maximum' if upper else 'minimum']


def retrieve(key):
    d=s.p
    if key in d.EXPANDED:return d.receipt_rates.read(d.receipt_rates.DATA/(key+'.json.gz'))
    assert key in d.RATES
    src=d.rates.read(d.rates.DATA/(key+'.json.gz'))
    obj=marks.read(d.rates.DATA.parent/'limits'/(key+'.json.gz'))
    for row,a in zip(src['examples'],obj['examples'],strict=True):
        assert all(row[k]==a[k] for k in ('group','slot','annotated','score','exact'))
    return obj


def run(field):
    assert field in ('score','exact')
    result={}
    for key in s.p.RATES+s.p.EXPANDED:
        src=retrieve(key)
        rows=src['examples']
        n=src['groups']
        count=Counter(x['group'] for x in rows)
        weights=[F(1,n*count[x['group']]) for x in rows]
        assert len(count)==n and sum(weights)==1
        for low,tag in [('n1','native'),('f1','fixed')]:
            def array(name):
                return np.array([[[x[name][marks.lookup(t,h,x['slot'])] for h in 'BMCO'] for x in rows]
                                 for t in (low,'n4')])
            values=array(field).astype(float)
            u=result[key+'.'+tag]={}
            for mode,flags in MODES.items():
                mask=np.zeros_like(values,bool)
                for name in flags:mask|=array(name).astype(bool)
                a,l=restrict(values,mask,weights,False)
                b,h=restrict(values,mask,weights,True)
                assert l<=a+1.e-13 and a<=b+1.e-13 and b<=h+1.e-13
                u[mode]=dict(calls=int(mask.sum()),requests=int(mask.any(axis=(0,2)).sum()),
                             lower=a,upper=b,monotone_low=l,monotone_high=h)
            for k,x in u.items():
                assert x['lower']-1e-13<=u['fixed']['lower']<=x['upper']+1e-13
                assert x['monotone_low']<=u['fixed']['monotone_low']+1e-13
                assert x['monotone_high']>=u['fixed']['monotone_high']-1e-13
    return result


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps({field:run(field) for field in ('score','exact')},indent=2))
