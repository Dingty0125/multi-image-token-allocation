"""Finite bounds on signed contributions from gains shared across two widths."""
import argparse
from collections import namedtuple
from itertools import product
import json
from pathlib import Path
import numpy as np
from . import rank_recovery as study

Counts=namedtuple('Counts','g h minus plus')
RELEASES=('totals','table')


def counts(n,g,h,minus=None,plus=None):
    """Record only those constraints that have actually been disclosed."""
    assert all(type(i) is int for i in (n,g,h))
    assert 0<=g<=n and abs(h)<=g
    assert (minus is None)==(plus is None)
    if minus is not None:
        assert type(minus) is type(plus) is int and min(minus,plus)>=0
        assert minus+plus<=g and plus-minus==h
    return Counts(g,h,minus,plus)


def quick(a,b):
    return [-min(a.g+a.h,b.g-b.h),min(a.g-a.h,b.g+b.h)]


def forced(a,b):
    """Sharp guarantee in one direction for unlinked pooled data with unknown overlap."""
    u,v,sign=(b,a,1) if b.g>=a.g else (a,b,-1)
    need=max(0,abs(u.h)-v.g)
    return sign*(1 if u.h>0 else -1)*need


def endpoints(u,k):
    """Smallest and largest achievable signed sums at one endpoint on k gains."""
    assert 0<=k<=u.g
    down=min(k,u.g-u.h-k)
    up=min(k,u.g+u.h-k)
    if u.minus is not None:
        down=min(down,u.minus)
        up=min(up,u.plus)
    assert -down<=up
    return -down,up


def exact(n,a,b,overlap=None):
    for x in (a,b):assert counts(n,*x)==x
    assert (a.minus is None)==(b.minus is None)
    start=max(a.g+b.g-n,0)
    end=min(a.g,b.g)
    if overlap is not None:
        assert type(overlap) is int and start<=overlap<=end
        start=end=overlap
    lo,hi=2*n+1,-2*n-1
    for k in range(start,end+1):
        al,ah=endpoints(a,k)
        bl,bh=endpoints(b,k)
        lo=min(lo,bl-ah)
        hi=max(hi,bh-al)
    q=quick(a,b)
    assert q[0]<=lo<=hi<=q[1]
    return [lo,hi]


def split_record(g,h):
    n=len(g)
    assert n and g.shape==h.shape==(n,) and np.isin(g,[0,1]).all()
    assert np.isin(h,[-1,0,1]).all() and (np.abs(h)<=g).all()
    return counts(n,int(g.sum()),int(h.sum()),int((h==-1).sum()),int((h==1).sum()))


def disclosures(g,h):
    n=g.shape[-1]
    a,b=[split_record(m,q) for m,q in zip(g,h,strict=True)]
    k=int(g[0]@g[1])
    results={}
    for key,(x,y) in zip(RELEASES,((counts(n,a.g,a.h),counts(n,b.g,b.h)),(a,b)),strict=True):
        results[key]=exact(n,x,y)
        results[key+'_k']=exact(n,x,y,k)
    return results


def nested(wide,tight):
    return wide[0]<=tight[0]<=tight[1]<=wide[1]


def summary(g,h,group=8):
    assert g.shape==h.shape and len(g)==2
    n=g.shape[1]
    assert group>0 and n%group==0
    mask=g[0]*g[1]
    delta=int((h[1]-h[0]).sum())
    observed=int(mask@(h[1]-h[0]))
    uniq=[split_record(m,q) for m,q in zip(g,h,strict=True)]
    groups=[disclosures(g[:,i:i+group],h[:,i:i+group]) for i in range(0,n,group)]
    labels={'quick':quick(*uniq)}
    for k,v in disclosures(g,h).items():
        labels['pool_'+k]=v
        labels['group_'+k]=[sum(p[k][j] for p in groups) for j in (0,1)]
        assert nested(v,labels['group_'+k])
    assert nested(labels['quick'],labels['pool_totals'])
    for block in ('pool_','group_'):
        for key in RELEASES:
            assert nested(labels[block+key],labels[block+key+'_k'])
        for tag in ('','_k'):
            assert nested(labels[block+'totals'+tag],labels[block+'table'+tag])
    records={}
    for key,(lo,hi) in labels.items():
        assert lo<=observed<=hi
        a,b=delta-hi,delta-lo
        strict=1 if (a>0 and delta>0) or (b<0 and delta<0) else 0
        records[key]=dict(shared=[lo,hi],membership=[a,b],required=strict,
                          guaranteed=abs(a if delta>0 else b) if strict else 0,
                          direction=1 if lo>0 else (-1 if hi<0 else 0))
    guarantee=forced(*uniq)
    for label in ('quick','pool_totals','pool_table'):
        rec=records[label]
        assert bool(rec['required'])==bool(guarantee)
        assert rec['guaranteed']==abs(guarantee)
        assert guarantee==0 or guarantee*delta>0
    return dict(low=uniq[0]._asdict(),high=uniq[1]._asdict(),common=int(mask.sum()),forced=guarantee,
                net=delta,shared=observed,membership=delta-observed,bounds=records)


def envelope(z,f):
    """Attainable gain counts and signed extremes after releasing flagged grades."""
    assert z.shape==f.shape and z.shape[0]==4
    assert np.isin(z,[0,1]).all() and np.isin(f,[0,1]).all()
    lowgain=np.ones(z.shape[1],int)
    highgain=np.zeros_like(lowgain)
    lo=2*lowgain
    hi=-lo
    for row in product([0,1],repeat=4):
        b,m,c,o=row
        keep=((np.asarray(row)[:,None]==z)|(f==1)).all(axis=0)
        g=(1-b)*o
        lowgain[keep]=np.minimum(lowgain[keep],g)
        highgain[keep]=np.maximum(highgain[keep],g)
        lo[keep]=np.minimum(lo[keep],g*(m-c))
        hi[keep]=np.maximum(hi[keep],g*(m-c))
    assert (lo<=hi).all() and (lowgain<=highgain).all()
    return dict(g_min=int(lowgain.sum()),g_max=int(highgain.sum()),
                h_min=int(lo.sum()),h_max=int(hi.sum()),flags=int(f.sum()))


def robust(a,b):
    """Signed guarantee on E and, in absolute value, the additional flip cost."""
    if a['g_max']<b['g_min']:
        u,v,d=b,a,1
    elif b['g_max']<a['g_min']:
        u,v,d=a,b,-1
    else:
        return 0
    plus=u['h_min']-v['g_max']
    minus=-u['h_max']-v['g_max']
    assert min(plus,minus)<=0
    return d*(max(0,plus)-max(0,minus))


def evaluate(folder=None):
    if not __debug__:raise RuntimeError('enable assertions')
    data={}
    identity=None
    for m in '37':
        marker,grades,free=study.collect(m,folder)
        if identity is None:identity=marker
        assert marker==identity
        for grade,values in grades.items():
            gains,_,scores,*_=study.decompose(values)
            for i,j in product(range(3),range(2)):
                name='.'.join((m,study.RANKS[i],study.CHANGES[j],grade))
                entry=data[name]=summary(gains[i,[j,2]],scores[i,[j,2]])
                a,b=[envelope(values[i,t],free[i,t]) for t in (j,2)]
                z=robust(a,b)
                signed=entry['forced']
                assert abs(z)<=abs(signed) and z*signed>=0
                flags=a['flags']+b['flags']
                assert abs(signed)-abs(z)<=flags
                entry.update(uncertain=dict(low=a,high=b,released=flags,forced=z,
                                             distance=abs(z)),distance=abs(signed))
    assert len(data)==24
    return data


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path)
    args=ap.parse_args()
    print(json.dumps(evaluate(args.data),indent=2,allow_nan=False))
