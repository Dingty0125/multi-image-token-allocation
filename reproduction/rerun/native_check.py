"""Compare split and direct development reads without printing a prediction or reference."""
from collections import Counter
from pathlib import Path
import argparse
import json
import math
from .score import plan,checked,read,item,inventory,grade,score,selection
from fraction_design import schedule,widths

KEYS = tuple(prefix+'sm'+m for prefix in ('kh','kc','kd','rk','sky') for m in '37')


def labels(work,source):
    if source=='mp':
        cases=selection(read(work/'mp_data'/'index.json')['rows'],True,0,1)
        g=cases[0]
        return g['key'],[[(q['qid'],q['labels']) for q in gal['items']] for gal in g['galleries']]
    uid,items=inventory(work,source,'dev')[0][0]
    return uid,[[(j,items[(j//2)^(j%2)]) for j in range(4)] for _ in range(2)]


def compare(counter,source,ref,raw,direct,top,sim):
    if type(top) is not bool or not math.isfinite(sim) or abs(sim)>1.01:
        raise ValueError('control measurements')
    def result(v):
        if source=='mp':
            s=grade(v['pred'],ref)
            return s['anls'],s['correct']
        s=score(source,v['pred'],ref)
        return s['correct'],s['strict']
    a,b=result(raw)
    c,d=result(direct)
    counter['controls']+=1
    counter['top_changed']+=int(not top)
    counter['strings']+=int(raw['pred']!=direct['pred'])
    counter['length']+=int(raw['generated']!=direct['generated'])
    counter['cap_changed']+=int(raw['capped']!=direct['capped'])
    counter['primary_changed']+=int(a!=c)
    counter['exact_changed']+=int(b!=d)
    counter['minimum_cosine']=min(counter.get('minimum_cosine',1.01),sim)


def check(work,key):
    if key not in KEYS:
        raise ValueError(key)
    for target in plan([key]):
        checked(target,work)
    spec=read(work/key/'spec.json')
    assert spec['smoke'] and spec['blocks']==1 and spec['split']=='dev'
    source=spec['dataset']
    record=read(item(work,key,0))
    uid,groups=labels(work,source)
    assert record['key']==uid
    if not key.startswith('sky'):
        n=768 if source=='mp' else 384
        assert [schedule(n,k) for k in widths(n)]==spec['settings']
    counter=Counter()
    paired=Counter() if key=='skysm7' else None
    for gal,rows in zip(record['galleries'],groups,strict=True):
        for level,recipe in zip(gal['levels'],spec['settings'],strict=True):
            for ans,(q,ref) in zip(level['answers'],rows,strict=True):
                assert ans['key']==q
                anchors=ans['anchors']
                direct=anchors.get('direct',anchors.get('answers'))
                for i,a,t,c in zip(recipe['anchors'],direct,anchors['top'],anchors['cos'],strict=True):
                    compare(counter,source,ref,ans['outputs'][i],a,t,c)
                if paired is not None:
                    assert len(direct)==9 and min(anchors['cos'])>.99 and all(anchors['top'])
                    alt=anchors['default']
                    for i,a,t,c in zip(recipe['anchors'],alt['direct'],alt['top'],alt['cos'],strict=True):
                        compare(paired,source,ref,ans['outputs'][i],a,t,c)
                        paired['below_gate']+=int(c<=.99)
                        if c<=.99 and not t:raise ValueError('default disagreement on flagged input')
    assert counter['controls']==spec['questions']*(18 if key.startswith('sky') else 12)
    if paired is not None:
        assert paired['controls']==144
        return dict(matched_math=dict(counter),default=dict(paired))
    return dict(counter)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    opts=p.parse_args()
    for name in opts.keys:
        print(name,json.dumps(check(opts.work,name),allow_nan=False,sort_keys=True))
