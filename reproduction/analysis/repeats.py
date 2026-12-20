"""Sensitivity to replicated page pairs with the same question digest."""
from argparse import ArgumentParser
import gzip
from itertools import product
import json
from pathlib import Path
import numpy as np
from . import execution,preview_width


def samples(meta,groups):
    n=len(groups)
    dup=meta['duplicates']
    assert n==meta['records'] and meta['groups']==len(set(groups))
    by_class=[tuple(x['rows']) for x in dup]
    ix=[j for items in by_class for j in items]
    assert all(type(j) is int and 0<=j<n for j in ix)
    assert len(set(ix))==len(ix) and meta['signatures']==n-len(ix)+len(dup)
    assert all(len(v)>1 and len({groups[t] for t in v})==1 for v in by_class)

    all_rows=np.ones(n)
    singles=all_rows.copy()
    singles[ix]=0.
    distinct=all_rows.copy()
    for items in by_class:
        distinct[list(items)]=1./len(items)
    yield 'original',all_rows
    yield 'exclude',singles
    yield 'distinct',distinct
    for j,choice in enumerate(product(*by_class)):
        w=singles.copy()
        w[list(choice)]=1.
        yield 'pick'+str(j),w


def estimates(values,group,w):
    count=np.bincount(group,weights=w)
    keep=count>0
    coeff=w/count[group].clip(min=1.e-16)/keep.sum()
    assert abs(coeff.sum()-1)<1.e-12
    return dict(groups=int(keep.sum()),mass=float(w.sum()),values=coeff@values)


def compare(meta,scores,detector,metric):
    assert len(scores)==len(detector)==meta['records']
    group=np.array([r['group'] for r in scores])
    assert all(s==r['group'] for s,r in zip(group,detector,strict=True))
    for x in meta['duplicates']:
        rows=[detector[i] for i in x['rows']]
        assert len({(r['small'],r['large'],r['st'],r['lt']) for r in rows})==1
        assert len({r['annotated'] for r in rows})==x['distinct_annotations']
    live,prior=(execution.contrast(np.asarray([r[k][metric] for r in scores],float))
                for k in ('live','prior'))
    small,large,tie,annotated=np.array([[r[k] for k in ('small','large','st','annotated')]
                                        for r in detector],int).T
    q=np.column_stack([(small==annotated).astype(int)-(large==annotated),
                        small!=large,tie])
    matrix=np.column_stack([live,prior,live-prior,q])
    names=[k+'.'+t for k in ('live','prior','change') for t in execution.TERMS]
    names+=['page_change','disagree','short_tie']
    assert matrix.shape==(meta['records'],27)
    size={}
    vals={}
    for name,w in samples(meta,group):
        z=estimates(matrix,group,w)
        vals[name]=z.pop('values')
        size[name]=z
    one=np.stack([v for t,v in vals.items() if t.startswith('pick')])
    result={}
    for j,key in enumerate(names):
        target={k:float(vals[k][j]) for k in ('original','exclude','distinct')}
        target.update(single_min=float(one[:,j].min()),single_max=float(one[:,j].max()))
        result[key]=target
    return dict(sizes=size,terms=result)


def report(root):
    folder=root/'execution'
    meta=json.loads(gzip.decompress((folder/'repeats.json.gz').read_bytes()))
    raw=execution.read(folder/'paeval3.json.gz')
    choices=preview_width.read(root/'preview'/'pweval3.json.gz')
    assert raw['groups']==choices['groups']==meta['groups']
    return dict(summary=meta,**{k:compare(meta,raw['rows'],choices['examples'],k) for k in ('score','exact')})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=execution.DATA.parent)
    args=parser.parse_args()
    print(json.dumps(report(args.data),indent=2,allow_nan=False))

