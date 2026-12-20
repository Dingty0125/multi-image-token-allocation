"""Recover sharp group-conditioned bounds via independent exact certificates."""
import argparse
import json
from . import cluster_margins as h,grade_reports as z


def release(groups):
    return [h.optimize(groups,s) for s in (-1,1)]


def evaluate(groups,proof):
    exact=[h.check(groups,s,v) for s,v in zip((-1,1),proof,strict=True)]
    return dict(witness=[v['value'] for v in proof],outer=[v['bound'] for v in proof],
                gap=[v['slack'] for v in proof],exact=all(exact))


def compute():
    for model in ('3','7'):
        for grade,ex,level,rows in z.take(model):
            name='.'.join((model,grade,ex,level))
            groups=[h.g.counts(rows[i:i+8]) for i in range(0,len(rows),8)]
            yield name,groups


def make(certificates=None):
    summary,proofs={},{}
    for name,groups in compute():
        proofs[name]=release(groups) if certificates is None else certificates[name]
        summary[name]=evaluate(groups,proofs[name])
    if certificates is not None:assert set(certificates)==set(proofs)
    assert len(proofs)==24
    return summary,proofs


if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--certificates',action='store_true')
    p.add_argument('--check',help='path to uncompressed solver certificates')
    a=p.parse_args()
    data=None
    if a.check:
        with open(a.check) as f:data=json.load(f)
    print(json.dumps(make(data)[int(a.certificates)],sort_keys=True,separators=(',',':')))
