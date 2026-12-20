"""Rational branch certificates for the four-session impossibility test, if needed."""
from fractions import Fraction as F
from math import lcm
from pathlib import Path
import json
from . import order_small as s

FILE='order-branches.json'


def structure(options):
    # One integer vector per distinct recorded twelve-margin vector within a case.
    unique=[list(dict.fromkeys(m for _,m in row)) for row in options]
    den=lcm(*(x.denominator for row in unique for m in row for x in m))
    ints=[[[int(x*den) for x in m] for m in row] for row in unique]
    return den,ints


def bound(rows,prices,given):
    """Integer numerator at a verified mixture of inequalities."""
    assert len(prices)==12 and sum(prices)>0 and min(prices)>=0 and all(type(t) is int for t in prices)
    return sum(max(sum(a*b for a,b in zip(opts[j],prices,strict=True))
                   for j in ([given[g]] if g in given else range(len(opts)))) for g,opts in enumerate(rows))


def verify(options,tree):
    den,rows=structure(options)
    assert sum(len(r) for r in rows)==tree['size']
    counts=[]
    def walk(node,given):
        if 'prices' in node:
            p=node['prices']
            assert set(node)=={'prices'}
            value=F(bound(rows,p,given),sum(p)*den*len(rows))
            assert value<=0
            counts.append(len(given))
            return value
        g=node['split']
        assert set(node)=={'split','parts'} and g not in given and 0<=g<len(rows)
        assert len(node['parts'])==len(rows[g])>=2
        return max(walk(k,{**given,g:j}) for j,k in enumerate(node['parts']))
    upper=walk(tree['proof'],{})
    return dict(upper=upper,leaves=len(counts),max_depth=max(counts),vectors=tree['size'])


def search(options,seconds):
    from time import monotonic
    import numpy as np
    from scipy.optimize import linprog
    start=monotonic()
    den,rows=structure(options)
    ids=[]
    n=sum(len(r) for r in rows)
    mask=np.zeros((len(rows),n+1))
    margins=np.ones((12,n+1))
    offset=0
    for g,r in enumerate(rows):
        group=np.arange(offset,offset+len(r))
        mask[g,group]=1
        margins[:,group]=-np.array(r,dtype=float).T/float(den*len(rows))
        ids.append(group)
        offset+=len(r)
    c=np.zeros(n+1)
    c[-1]=-1
    visited=0
    def step(given):
        nonlocal visited
        visited+=1
        if monotonic()-start>seconds:raise TimeoutError('integer certificate budget')
        limits=np.zeros((n+1,2))
        limits[:,1]=1
        limits[-1]=(-np.inf,np.inf)
        for g,j in given.items():limits[ids[g][j],0]=1
        r=linprog(c,A_ub=margins,b_ub=np.zeros(12),A_eq=mask,b_eq=np.ones(len(rows)),
                  bounds=limits,method='highs-ds',options={'dual_feasibility_tolerance':1e-10,
                                                        'primal_feasibility_tolerance':1e-10})
        assert r.success
        prices=[max(0,round(-float(v)*10**13)) for v in r.ineqlin.marginals]
        if bound(rows,prices,given)<=0:return dict(prices=prices)
        candidates=[(max(r.x[v]),g) for g,v in enumerate(ids) if g not in given and len(v)>1]
        if not candidates:raise ValueError('an integral branch remains')
        peak,g=min(candidates)
        if peak>1-1e-9:raise ValueError('fractional price bound is inconclusive')
        return dict(split=g,parts=[step({**given,g:j}) for j in range(len(ids[g]))])
    try:
        return dict(proof=step({}),size=n)
    finally:print('LP nodes',visited,'search seconds',monotonic()-start,flush=True)


def main():
    from argparse import ArgumentParser
    if not __debug__:raise RuntimeError('keep checks enabled')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--find',type=Path)
    p.add_argument('--data',type=Path,default=s.t.data.DATA)
    args=p.parse_args()
    options=s.menus(s.t.read(args.data),1)
    if args.find:
        proof=search(options,50)
        result=verify(options,proof)
        with args.find.open('x') as f:json.dump(proof,f,separators=(',',':'))
    else:
        result=verify(options,json.loads((args.data/FILE).read_bytes()))
    print(result,float(result['upper']))


if __name__=='__main__':main()
