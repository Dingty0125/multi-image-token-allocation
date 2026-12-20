"""Sensitivity to repeated receipt cues, item overlap, and omitting whole pairs."""
from collections import Counter
import argparse
import json
import gzip
import numpy as np
from . import receipt_rates as receipt
from .matched_effects import bootstrap_counts
from .panels import intervals

SEED = 261223
SUBSETS = ('cue','menu','isolated')
PATH = receipt.DATA.parent / 'overlap.json.gz'


def read(path=PATH):
    src = json.loads(gzip.decompress(path.read_bytes()))
    assert src['sizes']=={'dev':39,'eval':36,'train':186}
    assert src['fields']==['group',*SUBSETS,'component']
    rows = src['rows']
    assert len(rows)==186
    counts = Counter(row[-1] for row in rows)
    for i,(g,c,m,s,h) in enumerate(rows):
        assert g==i and 1>=c>=m>=s>=0 and s==int(m and counts[h]==1)
        assert 0<=h<=i and rows[h][-1]==h
    return src


def omit(values):
    """First count that allows a tie or reversal with at least one pair retained."""
    if not values or any(type(x) is not int for x in values):
        raise ValueError('nonempty integer values required')
    s = sum(values)
    if s==0:
        return 0
    direction = 1 if s>0 else -1
    remainder = abs(s)
    for j,v in enumerate(sorted((x*direction for x in values),reverse=True)[:-1],start=1):
        remainder -= v
        if remainder<=0:
            return j
    return None


def conditional(matrix,mask,weights):
    if len(matrix)!=len(mask) or not any(mask):
        raise ValueError('no eligible rows')
    selected = weights[:,mask]
    n = selected.sum(axis=1)
    if (n==0).any():
        raise ValueError(f'{int((n==0).sum())} draws with no eligible groups')
    values = matrix[mask]
    return values.mean(axis=0), (selected@values)/n[:,None]


def summarize(src,overlap,metric):
    mat = receipt.contrasts(src,metric)
    assert mat.shape==(186,5)
    data = np.array(overlap['rows'])
    freq = bootstrap_counts(len(mat),np.random.default_rng(SEED))
    samples = []
    values = []
    names = []
    sizes = {}
    for i,key in enumerate(SUBSETS,start=1):
        mask = data[:,i].astype(bool)
        sizes[key]=int(mask.sum())
        val,sample = conditional(mat,mask,freq)
        values.extend(val)
        samples.append(sample)
        names.extend(key+'.'+n for n in receipt.NAMES)
    result = intervals(np.array(values),np.column_stack(samples),names)
    assert len(result['scores'])==15
    scores = data[:,-1].tolist()
    counts = Counter(scores)
    largest = min(counts,key=lambda k:(-counts[k],k))
    rest = mat[data[:,-1]!=largest]
    assert len(rest)==186-counts[largest] and len(rest)>0
    omitted = {}
    for j,contrast in enumerate(receipt.NAMES):
        net = mat[:,j]*8
        assert np.array_equal(net,np.rint(net))
        omitted[contrast] = omit(net.astype(int).tolist())
    result.update(seed=SEED,metric=metric,component_sizes=sorted(counts.values(),reverse=True),
                  minimum_omissions=omitted,subset_counts=sizes,
                  outside_largest={k:float(v) for k,v in zip(receipt.NAMES,rest.mean(0),strict=True)})
    return result


def report(key):
    if key not in ('rktrain3','rktrain7'):
        raise ValueError(key)
    src = receipt.read(receipt.DATA/(key+'.json.gz'))
    info = read()
    return dict(key=key,overlap=info['counts'],
                **{x:summarize(src,info,x) for x in ('score','exact')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=['rktrain3','rktrain7'])
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    d=report(args.key)
    if args.full:
        print(json.dumps(d,allow_nan=False))
    else:
        print(d['overlap'])
        for measure in ('score','exact'):
            v=d[measure]
            print(measure,v['subset_counts'],'minimum omitted',v['minimum_omissions'])
            print('Outside largest',v['component_sizes'][0],v['outside_largest'])
            for k,s in v['scores'].items():
                print(k,*[round(100*s[t],3) if t in s else None for t in ('est','sim_lo','sim_hi')])
