"""Explore question origin on the same 399 ChartQA pairs, keeping both orders together."""
import argparse
from collections import Counter
import gzip
import json
from . import orders

LABELS = orders.DATA.parent/'chart_origin.json.gz'
SEED = 270104
FIELDS = ('gap.O','gap.C','gap.O-C','avg.O','avg.C-O','both.C-O','avg.B-O','both.B-O')
SETS = ('human','generated','difference')
PANELS = ('obtest3','b2qtest3')


def metadata():
    obj = json.loads(gzip.decompress(LABELS.read_bytes()))
    labels = obj['labels']
    assert len(labels)==len(obj['sizes'])==399
    assert all(len(row)==2 and set(row)<={0,1} for row in labels)
    assert sum(map(sum, labels))==603 and obj['unique_charts']==798
    return obj


def values(doc, meta, metric):
    import numpy as np
    assert doc['corpus']=='charts' and doc['groups']==len(meta['labels'])
    rows = sorted(doc['examples'], key=lambda item:(item['group'],item['iteration']))
    result=[]
    for i, row in enumerate(rows):
        g, j = divmod(i,2)
        assert row['group']==g and row['source']==row['iteration']==j and row['gallery']==0
        assert row['n']==meta['sizes'][g]
        x = orders.row_values(doc, row, metric)
        def term(k):
            if '-' not in k:
                return x[k]
            pre, a, b = k.replace('-', '.').split('.')
            return x[pre+'.'+a]-x[pre+'.'+b]
        result.append([term(k) for k in FIELDS])
    return np.asarray(result).reshape(doc['groups'],2,len(FIELDS))


def ratios(counts, labels, matrix):
    import numpy as np
    both = []
    for include in (labels,1-labels):
        n = counts @ include.sum(axis=1)
        if not (n>0).all():
            raise ValueError('Empty stratum in at least one draw')
        numerator = counts @ (matrix*include[:,:,None]).sum(axis=1)
        both.append(numerator / n[:,None])
    return np.hstack([*both,both[0]-both[1]])


def analyze(key, metric):
    import numpy as np
    from .panels import intervals
    from .matched_effects import bootstrap_counts
    assert key in PANELS
    obj = orders.read(orders.DATA/(key+'.json.gz'))
    assert obj['name']==key
    meta = metadata()
    labels = np.asarray(meta['labels'])
    matrix = values(obj,meta,metric)
    point = ratios(np.ones((1,len(labels))),labels,matrix)[0]
    weights = bootstrap_counts(len(labels),np.random.default_rng(SEED))
    draws = ratios(weights,labels,matrix)
    full = matrix.mean(axis=(0,1))
    prop = labels.mean()
    k = len(FIELDS)
    assert np.allclose(point[:k]*prop+point[k:2*k]*(1-prop), full, rtol=0, atol=1e-12)
    assert draws.shape==(10000,24)
    names = [part+'.'+term for part in SETS for term in FIELDS]
    total = intervals(point,draws,names)
    groups = Counter(''.join('H' if v else 'G' for v in row) for row in labels)
    return dict(key=key, grade=metric, seed=SEED, pairs=dict(groups),
                human=int(labels.sum()), generated=int((1-labels).sum()),
                overall=dict(zip(FIELDS,full.tolist(),strict=True)), joint=total)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=PANELS)
    p.add_argument('--exact',action='store_true')
    p.add_argument('--json',action='store_true')
    a=p.parse_args()
    result=analyze(a.key,'exact' if a.exact else 'score')
    if a.json:
        print(json.dumps(result,allow_nan=False))
        return
    print('Records by origin',result['human'],result['generated'],'pairs',result['pairs'])
    for name,row in result['joint']['scores'].items():
        print(name,*[round(100*row[k],3) if k in row else None for k in ('est','sim_lo','sim_hi')])


if __name__=='__main__':
    main()
