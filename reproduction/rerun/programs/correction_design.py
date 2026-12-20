"""Nonuniform weights as a positive shape, a share per image, and a global scale."""
from math import isfinite,fsum
from itertools import product

LABELS=('O','C','G','P','S','SQ','SP','L','LQ','LP')
DIFF=('O-C','G-P','SQ-SP','LQ-LP','G-O','P-C','S-G','L-G','SQ-G','SP-P','S-SQ','L-LQ')
def fixed(n,ids):
    assert ids==sorted(set(ids)) and 0<=min(ids)<=max(ids)<n*2
    a=sum(t<n for t in ids)
    k=len(ids)
    assert 0<a<k<2*n
    return [a,k-a]
def weights(n,ids,trace):
    a,b=fixed(n,ids)
    k=a+b
    assignment={}
    gone=sorted(set(range(2*n)).difference(ids))
    for code in ('S','L'):
        pairs=trace[code]
        assert len(pairs)==len(gone)
        w=[1.]*k
        for j,(where,score) in zip(gone,pairs,strict=True):
            assert 0<=where<k and isfinite(score) and abs(score)<=1+1e-5
            if code=='L':assert j//n==ids[where]//n
            w[where]+=max(0,score)
        assignment[code]=w
    profiles={}
    for name in LABELS:
        total=k if name in ('O','C') else 2*n
        q=assignment.get(name[0],[1.]*k)
        if name in ('S','L'):
            w=[v*(total/fsum(q)) for v in q]
        else:
            c=total*(a/k) if name in ('O','G','SQ','LQ') else total/2
            if name=='O':c=a
            x,y=c/fsum(q[:a]),(total-c)/fsum(q[a:])
            w=[v*x for v in q[:a]]+[v*y for v in q[a:]]
        assert len(w)==k and abs(fsum(w)-total)<1.e-7
        assert all(isfinite(t) and t>0 for t in w)
        profiles[name]=w
    assert all(t==1 for t in profiles['O'])
    return profiles
def metadata(n,ids,w,trace):
    a,b=fixed(n,ids)
    h=sorted(set(range(2*n))-set(ids))
    cross=[j//n!=ids[u]//n for j,(u,s) in zip(h,trace['S'],strict=True)]
    total=fsum(max(0,s) for u,s in trace['S'])
    return dict(cross=sum(cross),removed=len(h),sent=fsum(max(s,0) for hit,(_,s) in zip(cross,trace['S']) if hit),
                assigned=total,mass={k:[fsum(z[:a]),fsum(z[a:])] for k,z in w.items()})
def family(src):
    axis=('gap','avg') if src=='charts' else ('correct','margin')
    return [t+'.'+s for t,s in product(axis,DIFF)]
