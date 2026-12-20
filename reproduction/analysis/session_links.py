"""Post hoc wording-cluster sensitivity, holding every original unit's point weight fixed."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from . import session_results as s


def connected(rows):
    parts=[]
    for case,terms in enumerate(rows):
        block={case}
        for i,theirs in enumerate(rows[:case]):
            if set(terms)&set(theirs):
                prior=next(g for g in parts if i in g)
                block.update(prior)
        parts=[b for b in parts if b.isdisjoint(block)]+[block]
    return sorted(sorted(p) for p in parts)


def groups(root=s.src.DATA):
    data=json.loads((root/'arrival'/'question-links.json').read_bytes())
    assert len(data)==119 and all(len(r)==len(set(r))==4 for r in data)
    assert {k for r in data for k in r}==set(range(465))
    links=connected(data)
    assert Counter(map(len,links))=={1:101,2:4,3:2,4:1}
    assert sorted(j for block in links for j in block)==list(range(119))
    return links


def analyze(cube,links,names,seed):
    n=len(links)
    size=max(map(len,links))
    weights=np.array([len(b)/size for b in links])
    grouped=np.stack([cube[b].sum(0)/size for b in links])
    rng=np.random.default_rng(seed)
    draws=np.stack([np.bincount(x,minlength=n) for x in rng.integers(n,size=(10000,n))])
    table=s.ci.analyze(grouped,weights,draws,names,seed)
    s.near([table['scores'][k]['est'] for k in names],cube[:,:,0].mean(0))
    return table


def report(root=s.src.DATA):
    links=groups(root)
    views,paired,rows,_=s.src.read(root)
    values=[s.view(*x)[0] for x in zip(views,paired,rows,strict=True)]
    cube=np.stack(values).reshape(119,2,35,4,5).mean(1)
    runs={k:analyze(cube[:,:,i],links,list(s.p.NAMES),s.SEED) for i,k in enumerate(s.METRICS)}
    return dict(pairs=len(cube),groups=len(links),seed=s.SEED,panels=runs)


if __name__=='__main__':
    if not __debug__:
        raise ValueError('keep assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=s.src.DATA)
    print(json.dumps(report(parser.parse_args().data),allow_nan=False))
