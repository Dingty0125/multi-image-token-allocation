"""Finite Monte Carlo precision in the post hoc 239-cluster page-bank analysis."""
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
from . import bank_links as linked

BATCH=2000


def data(root):
    b=linked.b
    x,views,session,_=b.data.read(root)
    pieces=[]
    groups=json.loads((root/'arrival/bank-links.json').read_bytes())
    assert len(groups)==239 and sorted(j for g in groups for j in g)==list(range(292))
    for panel in b.data.PANELS:
        a=b.summarize(panel,views[panel],x['rows'][panel],session)
        weights=a['weight']
        size=len(weights)
        assert size=={'window':119,'double':173}[panel]
        mapping=np.zeros((239,size))
        for i,g in enumerate(groups):
            for q in g:
                if (q<119)==(panel=='window'):mapping[i,q if q<119 else q-119]=1.
        assert np.all(mapping.sum(0)==1)
        totals=a['totals'][:,:,0,0]
        pieces.append((mapping@totals,mapping@weights))
    assert tuple(b.data.PANELS)==('window','double')
    return pieces


def estimate(pieces,seed,n):
    assert n>=10000 and n%BATCH==0
    names=linked.b.p.NAMES
    point=np.concatenate([x.sum(0)/w.sum() for x,w in pieces])
    assert point.shape==(18,)
    rng=np.random.Generator(np.random.PCG64(seed))
    draws=np.empty((n,18),dtype=np.float64)
    for i in range(0,n,BATCH):
        groups=rng.integers(239,size=(BATCH,239))
        counts=np.bincount((groups+np.arange(BATCH)[:,None]*239).ravel(),minlength=BATCH*239).reshape(BATCH,239)
        assert np.all(counts.sum(1)==239)
        output=[]
        for m,w in pieces:
            den=counts@w
            assert den.min()>0
            output.append((counts@m)/den[:,None])
        draws[i:i+BATCH,:]=np.concatenate(output,axis=1)
    se=draws.std(axis=0,ddof=1)
    assert (se>1.e-12).all()
    draws-=point
    draws/=se
    np.abs(draws,out=draws)
    mx=draws.max(1)
    crit=float(np.quantile(mx,.95,method='inverted_cdf'))
    scores={}
    for k,v,s in zip(names,point,se,strict=True):
        scores[k]=dict(est=float(v),se=float(s),sim_lo=float(v-s*crit),sim_hi=float(v+s*crit))
    return dict(seed=seed,draws=n,critical=crit,scores=scores)


def report(root=linked.b.data.DATA):
    panels=data(root)
    lower=[estimate(panels,i,10000) for i in range(261321,261341)]
    q=linked.report(root)['panels']['default.score']
    for k,r in lower[0]['scores'].items():
        assert all(abs(v-q['scores'][k][j])<1.e-11 for j,v in r.items())
    assert abs(lower[0]['critical']-q['critical'])<1.e-11
    high=[estimate(panels,i,1000000) for i in range(261321,261324)]
    def subset(t):
        return dict(seed=t['seed'],draws=t['draws'],critical=t['critical'],
                    upper=t['scores']['double.Ub-W']['sim_hi'],lower=t['scores']['double.A-Ub']['sim_lo'])
    return dict(small=list(map(subset,lower)),large=high)


if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=linked.b.data.DATA)
    print(json.dumps(report(p.parse_args().data),allow_nan=False))
