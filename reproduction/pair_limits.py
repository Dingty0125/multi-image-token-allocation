"""Sharp projections for four binary columns from the six pairwise tables.

Use integer counts for unit atoms, or fractions for freely divisible mass.
No sample records or optimization packages are required.
"""
from fractions import Fraction as F
from itertools import product
from math import ceil, floor

SIGNS=(1,-1,-1,1)
BITS=("00","01","10","11")


def column(sizes,total,kz,sz):
    # With t=KSZ, the four successes in k,s order are offset[i]+SIGNS[i]*t.
    offset=(total-kz-sz,sz,kz,F(0))
    lower=max(-u if e>0 else u-n for e,u,n in zip(SIGNS,offset,sizes))
    upper=min(n-u if e>0 else u for e,u,n in zip(SIGNS,offset,sizes))
    if lower>upper:
        raise ValueError("the given column cannot fit the four cell sizes")
    return offset,(lower,upper)


def tighten(interval,slope,slack):
    """Intersect with slope*t <= slack."""
    a,b=interval
    if slope>0:b=min(b,slack/slope)
    elif slope<0:a=max(a,slack/slope)
    elif slack<0:raise ValueError("incompatible intersections")
    return a,b


def interval(lo,hi,counts):
    if counts:lo,hi=F(ceil(lo)),F(floor(hi))
    if lo>hi:raise ValueError("no realization with the specified masses")
    return lo,hi


def projections(sizes,v,w,kv,sv,kw,sw,vw,counts=False):
    """Return sharp ranges of KSV, KSW, their sum and their difference.

    sizes are masses of the K,S cells 00,01,10,11. v,w are the other
    two column totals. Two-letter inputs denote intersection masses.
    """
    if len(sizes)!=4:raise ValueError("expected four cell sizes")
    units=[F(str(x)) for x in (*sizes,v,w,kv,sv,kw,sw,vw)]
    if min(units)<0:raise ValueError("negative mass")
    if counts and any(x.denominator!=1 for x in units):
        raise ValueError("integer counts required")
    sizes=units[:4]
    v,w,kv,sv,kw,sw,vw=units[4:]
    a,(la,ha)=column(sizes,v,kv,sv)
    b,(lb,hb)=column(sizes,w,kw,sw)
    sums=(la+lb,ha+hb)
    gaps=(la-hb,ha-lb)
    for mask in product((0,1),repeat=4):
        subset=[i for i in range(4) if mask[i]]
        slope=sum(SIGNS[i] for i in subset)
        # Sum of the positive parts of V_i+W_i-n_i cannot exceed VW.
        offset=sum(a[i]+b[i]-sizes[i] for i in subset)
        sums=tighten(sums,slope,vw-offset)
        # VW cannot exceed sum_i min(V_i,W_i). Start from sum_i W_i.
        offset=w+sum(a[i]-b[i] for i in subset)
        gaps=tighten(gaps,-slope,offset-vw)
    u,U=interval(*sums,counts)
    t,T=interval(*gaps,counts)
    # For fixed x=KSV, y=KSW must lie in [l(x),h(x)]. Compare every
    # lower with every upper. The endpoints are integral at integral x.
    def l(x):return max(lb,u-x,x-T)
    def h(x):return min(hb,U-x,x-t)
    first,last=interval(max(la,u-hb,lb+t,(u+t)/2),min(ha,hb+T,U-lb,(U+T)/2),counts)
    bottom,top=interval(max(lb,u-ha,la-T,(u-T)/2),min(hb,ha-t,U-la,(U-t)/2),counts)
    assert l(first)<=h(first) and l(last)<=h(last)
    # x+l(x), x+h(x), x-h(x), and x-l(x) all increase weakly.
    return dict(KSV=[first,last],KSW=[bottom,top],
                sum=[first+l(first),last+h(last)],
                difference=[first-h(first),last-l(last)])


def components(cells,v,w,kv,sv,kw,sw,vw,counts=False):
    n=[F(str(cells[key])) for key in BITS]
    v,w,kv,sv,kw,sw,vw=(F(str(x)) for x in (v,w,kv,sv,kw,sw,vw))
    p=projections(n,v,w,kv,sv,kw,sw,vw,counts)
    a,b=p["KSV"]
    c,d=p["KSW"]
    i,j=p["sum"]
    r=n[1]+n[2]
    shift=r+2*n[3]-v-w
    both=kv+sv+kw+sw
    return dict(P_differ=[kv+sv-2*b-n[2],kv+sv-2*a-n[2]],
                Q_differ=[n[1]-kw-sw+2*c,n[1]-kw-sw+2*d],
                shift_differ=[r-both+2*i,r-both+2*j],
                shift_agree=[shift-r+both-2*j,shift-r+both-2*i])
