"""Post hoc sensitivity linking repetitions of any exact wording across both cache panels."""
import argparse
from pathlib import Path
import json
import numpy as np
from . import bank_results as b


def samples(links):
    n=len(links)
    assert n==239 and sorted(i for g in links for i in g)==list(range(292))
    assert links==sorted(sorted(g) for g in links) and all(links)
    assert sum(g[0]<119<=g[-1] for g in links)==12
    owner=np.empty(292,int)
    for j,g in enumerate(links):owner[g]=j
    rng=np.random.Generator(np.random.PCG64(b.SEED))
    indices=rng.integers(n,size=(b.N,n))
    counts=np.stack([np.bincount(x,minlength=n) for x in indices])
    assert (counts.sum(axis=1)==239).all()
    return {'window':counts[:,owner[:119]],'double':counts[:,owner[119:]]}


def report(root=b.data.DATA):
    x,vs,session,_=b.data.read(root)
    panels={k:b.summarize(k,vs[k],x['rows'][k],session) for k in b.data.PANELS}
    links=json.loads((root/'arrival/bank-links.json').read_bytes())
    draws=samples(links)
    interval={k:b.inference(panels,draws,j)['family'] for j,k in enumerate(b.primary.METRICS)}
    return dict(groups=len(links),seed=b.SEED,primary='default.score',panels=interval)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=b.data.DATA,type=Path)
    print(json.dumps(report(p.parse_args().data),allow_nan=False))
