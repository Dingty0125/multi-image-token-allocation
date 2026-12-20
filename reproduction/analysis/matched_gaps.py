"""Descriptive sensitivity across two native implementations at the original predicted orientation."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import mixed as app

GRADES=('score','exact')
W={96:'n1',384:'n4'}


def bitvec(x):
    a=np.asarray(x)
    if a.ndim!=1 or not len(a) or not np.isin(a,[0,1]).all():
        raise ValueError('expected a non-empty vector of binary grades or flags')
    return a.astype(np.int32)


def total(x):
    return int(np.sum(x))


def bounds(lo,hi):
    assert (lo<=hi).all()
    return [total(lo),total(hi)]


def sign(x):
    return int(x>0)-int(x<0)


def directions(interval):
    lo,hi=interval
    return sign(lo) if sign(lo)==sign(hi) else 0


def range_for_path(a,b,fa,fb):
    lo=np.where(fa,0,a)-np.where(fb,1,b)
    hi=np.where(fa,1,a)-np.where(fb,0,b)
    assert np.all((lo<=a-b)&(a-b<=hi))
    return lo,hi


def compare(direct_l,direct_r,split_l,split_r,flags=None):
    """A path is ordinarily shared across both arms. Relax this only for the outer envelope."""
    x,y,u,v=map(bitvec,(direct_l,direct_r,split_l,split_r))
    n=len(x)
    assert len(y)==len(u)==len(v)==n
    if flags is None:flags=[np.zeros_like(x) for _ in range(4)]
    a,b,c,e=map(bitvec,flags)
    assert len(a)==len(b)==len(c)==len(e)==n
    d=x-y
    s=u-v
    d0,d1=range_for_path(x,y,a,b)
    s0,s1=range_for_path(u,v,c,e)
    dl,dr=total(x!=u),total(y!=v)
    coupling=bounds(np.minimum(d,s),np.maximum(d,s))
    separate=bounds(np.minimum(x,u)-np.maximum(y,v),np.maximum(x,u)-np.minimum(y,v))
    adverse=bounds(np.minimum(d0,s0),np.maximum(d1,s1))
    shared=sorted((total(d),total(s)))
    l,h=shared
    assert separate[0]<=coupling[0]<=l<=h<=coupling[1]<=separate[1]
    assert adverse[0]<=coupling[0]<=coupling[1]<=adverse[1]
    assert separate[1]-separate[0]==dl+dr
    assert coupling[1]-coupling[0]==total(abs(d-s))
    assert h-l<=dl+dr
    assert directions(shared)==(sign(total(d)) if total(d)*total(s)>0 else 0)
    assert all(directions(z) in (0,directions(shared)) for z in (coupling,separate,adverse))
    return dict(n=n,direct=[total(x),total(y)],split=[total(u),total(v)],
                direct_net=total(d),split_net=total(s),split_minus_direct=total(s-d),
                changed_left=dl,changed_right=dr,bound=dl+dr,changed_gap=total(d!=s),
                shared_sign=directions(shared),coupled=coupling,independent=separate,
                direct_flags=bounds(d0,d1),split_flags=bounds(s0,s1),coupled_flags=adverse)


def comparisons():
    out={}
    for k in app.WIDTHS:
        pairs=[(x,y) for x,y in app.ordinary_pairs(k) if x[1]!='one' and y[1]!='one']
        assert len(pairs)==8
        for x,y in pairs:
            assert x!=y and x[0]==y[0]==k
            u,v=(W[k],*x[1:]),(W[k],*y[1:])
            for slot in (0,1):
                assert len({app.index(*t,slot) for t in (x,y,u,v)})==4
            out[app.pairname(x,y)]=(x,y,u,v)
    assert len(out)==16
    return out


def physical(t,slot):
    k,r,a=t
    # Reconstruct by spelling the physical display columns independently of app.index.
    assert k in W and r in app.RANKS and a in ('B','O')
    tail=(r if slot==0 else r[::-1])+'.'+a+('' if a=='B' else str(slot))
    return f'{k}.'+tail,W[k]+'.'+tail


def cross_check(z,chosen):
    changed={}
    for k in app.WIDTHS:
        for r in app.RANKS:
            for a in 'BO':
                t=(k,r,a)
                look=[physical(t,s) for s in (0,1)]
                look=[(app.COLS.index(i),app.COLS.index(j),z['links'].index('direct.'+i)) for i,j in look]
                fields=list(GRADES)+['cap','tie']
                for f in fields:
                    n=0
                    for j,row in enumerate(z['examples']):
                        m,b,link=look[row['slot']]
                        u,v=row[f][m],row[f][b]
                        assert u==chosen[t][f][j] and v==chosen[(W[k],r,a)][f][j]
                        if f!='tie':assert (u!=v)==row['changes'][f][link]
                        n+=int(u!=v)
                    changed[t,f]=n
    return changed


def reader(z):
    chosen=app.select(z)
    discrepancies=cross_check(z,chosen)
    records={}
    for g in GRADES:
        base,limits=app.matrices(z,'direct',g,chosen)
        rows={}
        for name,arms in comparisons().items():
            q=[chosen[a] for a in arms]
            row=compare(*(item[g] for item in q),flags=[item['cap']|item['tie'] for item in q])
            assert row['changed_left']==discrepancies[arms[0],g]
            assert row['changed_right']==discrepancies[arms[1],g]
            key=z['name'][-1]+'.'+name
            assert row['n']==1488 and row['direct_net']==int(8*base[key].sum())
            assert row['direct_flags']==limits[key]
            rows[key]=row
        records[g]=rows
    return records


def evaluate(folder=None):
    if not __debug__:raise RuntimeError('enable assertions')
    p=app.DATA if folder is None else Path(folder)/'mixed'
    data=[app.read(p/(key+'.json.gz')) for key in app.KEYS]
    for z in data:
        app.reconcile(z,folder)
        assert sum(t['slot']!=t['annotated'] for t in z['examples'])==16
    for a,b in zip(*(z['examples'] for z in data),strict=True):
        assert all(a[t]==b[t] for t in app.IDS+('same',))
    panels=list(map(reader,data))
    ans={g:{k:v for p in panels for k,v in p[g].items()} for g in GRADES}
    assert all(len(v)==32 for v in ans.values())
    return ans


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graded',type=Path)
    print(json.dumps(evaluate(p.parse_args().graded),indent=2,allow_nan=False))
