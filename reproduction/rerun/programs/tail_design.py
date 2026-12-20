"""Agreed supports and key-weight schedules. No prompts or answer fields are used."""
from collections import Counter
from hashlib import sha256
import json
from math import isfinite,ceil

N,CAP=384,24
WIDTHS=(96,384)
FULL=('U','V','copyU','copyV','rotateU','rotateV','altU','altV')
COMPACT=('UU','UV','VU','VV','F')   # visual then nonvisual, or a fresh core
MODES=(0,1)
CONTROL=900
CEILING=21600
HOLD=21600
MAX_PEAK=23000   # decimal MB of allocated device tensors


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def orient(d,w):
    assert d in MODES and w in MODES
    left=(192,336)[w]
    return [left,N-left][::1-2*d]


def supports(weights,k,d):
    """Select in rank order. Raster order specifies both feature rotation and copy."""
    assert k in WIDTHS and d in MODES
    assert len(weights)==2 and all(len(row)==N and all(isfinite(q) and q>=0 for q in row) for row in weights)
    ranks=[sorted(range(j*N,(j+1)*N),key=lambda x:(-weight[x%N],x)) for j,weight in enumerate(weights)]
    a,b=ranks[d],ranks[1-d]
    r=sorted(a[:k//2]+b[:k//8])
    assert len(set(r))==5*k//8
    u=sorted(a[:k//2]+b[:k//2])
    v=sorted(a[:7*k//8]+b[:k//8])
    assert sorted(set(u)&set(v))==r
    physical=[]
    for i,ident in enumerate(FULL):
        keep=u if i%2==0 else v
        dest=sorted(set(keep)-set(r))
        side=d if i%2 else 1-d
        donors=sorted(j for j in r if j//N==side)
        total,h=len(dest),len(donors)
        assert total==3*k//8 and all(j//N==side for j in dest)
        if i<2:
            values=keep
        elif i<6:
            if i<4:
                src=[donors[((2*j+1)*h)//(2*total)] for j in range(total)]
                assert set(Counter(src).values())==({1} if i%2 else {3})
            else:
                assert total%2==0
                src=dest[total//2:]+dest[:total//2]
                assert sorted(src)==dest
            repl=dict(zip(dest,src,strict=True))
            values=[repl.get(j,j) for j in keep]
            assert [j for j,t in zip(keep,values,strict=True) if j!=t]==dest
        else:
            width=36 if k==96 else 48
            pos=7*k//8 if i%2 else k//2
            order=ranks[side]
            assert pos+width<=N
            drop=order[pos-width:pos]
            take=order[pos:pos+width]
            assert set(drop)<=set(dest) and set(take).isdisjoint(keep)
            keep=values=sorted((set(keep)-set(drop))|set(take))
        assert len(keep)==len(values)==len(set(keep))==k and set(r)<=set(keep)
        assert all(j//N==t//N and (j not in r or j==t) for j,t in zip(keep,values,strict=True))
        physical.append(dict(name=ident,keep=keep,values=values))
    return dict(k=k,d=d,core=r,physical=physical)


def full(d):
    rows=[]
    for i,name in enumerate(FULL):
        for restrict in range(2 if i<4 else 1):
            for w in MODES:
                rows.append(dict(name=('hide' if restrict else '')+name+str(w),
                                 core=bool(restrict),action=[i,*orient(d,w)]))
    assert len(rows)==len(set(t['name'] for t in rows))==24
    return rows


def compact():
    return [dict(name=tag+str(w),d=d,action=[5*d+i,*orient(d,w)])
            for d in MODES for i,tag in enumerate(COMPACT) for w in MODES]


def labels():
    tags=[r['name'] for r in full(0)]+[r['name'] for r in compact() if r['d']==0]
    assert len(tags)==len(set(tags))==34
    return tags


def totals(k):
    assert k in WIDTHS
    return dict(k=k,c=k*5//8,full=[full(d) for d in MODES],compact=compact())


def native(ids):
    return [[i,sum(x<N for x in row),sum(x>=N for x in row)] for i,row in enumerate(ids)]


def project(dev,elapsed=0):
    """Dev records include measured wall, setup and one unaugmented two-order pair."""
    assert set(dev)=={'3b','7b'} and type(elapsed) is int and elapsed>=0
    charge=elapsed
    budget={}
    for key,v in dev.items():
        wall=v['wall']
        assert type(wall) is int and 0<wall<=CONTROL
        assert all(isfinite(v[k]) and v[k]>0 for k in ('normal','setup','extra','peak_MB'))
        assert v['normal']+v['setup']+v['extra']<=wall
        charge+=wall
        # Include measured interpreter startup, beyond timed setup and development.
        budget[key]=ceil(120+1.25*(wall-v['normal']-v['extra']+186*v['normal']))
    return dict(charged=charge,remaining=CEILING-charge,projected=budget,
                fits=(charge+sum(budget.values())<=CEILING and
                      all(v['peak_MB']<MAX_PEAK for v in dev.values())))
