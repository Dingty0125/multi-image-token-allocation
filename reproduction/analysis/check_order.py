"""Retrospective measurement order comparison. All stopping inequalities use integers."""
from statistics import mean
from math import lcm
from fractions import Fraction as F
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
from . import selected_cost as study,selected_log as log,transfer_data as d

RANDOM={'double':261322,'triple':261323}
B=1000
RULES=('J','C-Z','uniform')


def schedule(cells):
    off=[x for x in cells if not x.selected]
    assert [(t.row,t.slot) for t in off]==sorted((t.row,t.slot) for t in off)
    weights={k:[abs(t.w*t.slope(k)) for t in off] for k in RULES[:2]}
    weights['uniform']=[F(0)]*len(off)
    priorities={}
    for k,v in weights.items():
        rank={x:i for i,x in enumerate(sorted(set(v),reverse=True))}
        priorities[k]=[rank[x] for x in v]
    return off,priorities


def integers(initial,deltas):
    scale=lcm(initial.denominator,*(x.denominator for x in deltas))
    def as_int(x):
        q=x*scale
        assert q.denominator==1
        return q.numerator
    return as_int(initial),[as_int(t) for t in deltas]


def fixture(cells,off,grades):
    lo=study.lower(log.conditional(cells,{}))
    def row(k):
        diffs=[]
        for x in off:
            a=x.w*x.slope(k)
            diffs.append(a*grades[x.row,x.slot]-min(a,0))
        assert min(diffs)>=0
        return integers(lo[k],diffs)
    return row('J'),row('C-Z')


def actions(order,case):
    (a,x),(b,y)=case
    if a>0 and b>0:return 0
    for j,k in enumerate(order,1):
        a+=x[k]
        b+=y[k]
        if a>0 and b>0:return j
    # This empirical benchmark has positive complete-table effects in all twelve cells.
    raise ValueError('a complete grade table failed the majority condition')


def summary(sample):
    assert len(sample)==B
    a=sorted(sample)
    return dict(mean=mean(sample),lo=a[49],q50=a[499],hi=a[949],minimum=a[0],maximum=a[-1])


def contrast(x,y):
    v=[a-b for a,b in zip(x,y,strict=True)]
    return dict(**summary(v),saved=sum(q<0 for q in v),equal=v.count(0),extra=sum(q>0 for q in v))


def report(panel,root=d.arrivals.DATA):
    assert __debug__ and panel in RANDOM
    views=d.loaded(panel,root)
    cases={}
    first=None
    for pair in d.CELLS:
        x,grades=study.inputs(views,pair)
        off,ranks=schedule(x)
        if first is None:first=off,ranks
        else:assert (off,ranks)==first
        cases['.'.join(pair)]=fixture(x,off,grades)
    rng=np.random.Generator(np.random.PCG64(RANDOM[panel]))
    values={c:{k:[] for k in RULES} for c in cases}
    default={k:sorted(range(len(off)),key=ranks[k].__getitem__) for k in RULES}
    orders=[]
    for _ in range(B):
        perm=rng.permutation(len(off)).tolist()
        orders.append(perm)
        for k in RULES:
            order=sorted(perm,key=ranks[k].__getitem__)
            for code,f in cases.items():values[code][k].append(actions(order,f))
    out={}
    for c,m in values.items():
        out[c]=dict(default={k:actions(default[k],cases[c]) for k in RULES[:2]},
                    costs={k:summary(v) for k,v in m.items()},
                    differences={k:contrast(m['J'],m[k]) for k in RULES[1:]},
                    checksum=loghash(m))
    return dict(panel=panel,seed=RANDOM[panel],draws=B,actions=len(off),permutations=loghash(orders),cells=out)


def loghash(value):
    from hashlib import sha256
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('panel',choices=list(RANDOM))
    cli.add_argument('--data',type=Path,default=d.arrivals.DATA)
    args=cli.parse_args()
    print(json.dumps(report(args.panel,args.data),sort_keys=True,allow_nan=False))
