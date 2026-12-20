"""Enumerate ordinary signatures on pairs of trials. This finite count uses no resampling."""
from collections import Counter
from pathlib import Path
import gzip
import json
import argparse

DATA=Path(__file__).resolve().parents[1]/'data'/'matches'
CONDITIONS=dict(reader=('grade','strict','both','stable'),rank=('grade','strict','both','stable'),
                reference=('grade','strict','stable'),route=('grade','strict','stable'),timing=('grade','strict'))


def check(obj):
    n={'photo':136,'cord':36}[obj['name']]
    assert obj['groups']==n
    records=set()
    for r in obj['rows']:
        t=r['test']
        key=t,r['group'],r['fixed'],r['display'],r['arm']
        assert key not in records
        records.add(key)
        assert len(r['direction'])==2 and set(r['direction'])<={-1,0,1}
        assert r['fixed'] in (0,1) and r['display'] in (0,1)
        assert r['arm'] in range(4 if t=='timing' else 2)
        assert 0<=r['group']<n
        bits=[r[k] for k in CONDITIONS[t]]
        assert set(bits)<={0,1} and sorted(bits,reverse=True)==bits
        if t=='reference':assert r['correct']==1
        if t=='route':assert r['correct'] in (0,1)
    for k in CONDITIONS:
        if k=='route':
            continue
        assert sum(r['test']==k for r in obj['rows'])==n*(16 if k=='timing' else 8)


def load(corpus,folder=DATA):
    obj=json.loads(gzip.decompress((folder/(corpus+'.json.gz')).read_bytes()))
    assert obj['name']==corpus
    check(obj)
    return obj


def aggregate(rows):
    matrix=Counter(tuple(r['direction']) for r in rows)
    m=[[matrix[i,j] for j in (-1,0,1)] for i in (-1,0,1)]
    disagree=[r for r in rows if r['direction'][0]!=r['direction'][1]]
    opposed=[r for r in rows if r['direction'][0]*r['direction'][1]<0]
    def ng(seq):
        return len(set(r['group'] for r in seq))
    return dict(n=len(rows),galleries=ng(rows),matrix=m,unequal=len(disagree),opposite=len(opposed),
                unequal_galleries=ng(disagree),opposite_galleries=ng(opposed),
                left=sum(r['direction'][0] for r in rows),right=sum(r['direction'][1] for r in rows),
                selector_errors=sum(r.get('correct')==0 for r in rows))


def report(obj):
    check(obj)
    result={}
    for t,levels in CONDITIONS.items():
        for fixed in (0,1):
            allrows=[r for r in obj['rows'] if r['test']==t and r['fixed']==fixed]
            detail={'all':aggregate(allrows)}
            detail.update({k:aggregate([r for r in allrows if r[k]]) for k in levels})
            result[t+'.'+str(fixed)]=detail
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    out={k:report(load(k,args.data)) for k in ('photo','cord')}
    if args.json:
        print(json.dumps(out,indent=2))
    else:
        print('corpus, test, match criterion, cases, galleries, unequal, strictly opposed')
        for corpus,blocks in out.items():
            for name,tiers in blocks.items():
                for level,v in tiers.items():
                    print(corpus,name,level,v['n'],v['galleries'],v['unequal'],v['opposite'])
