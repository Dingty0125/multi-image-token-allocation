"""Paired sensitivity to the reserved answer on two original-question panels."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from . import document_mix as dm, execution, gallery_choices as gallery

NAME='reserved.json.gz'
GRADES=('score','exact')
ARMS={'mix':dm.NAMES,'live':execution.ARMS,'prior':execution.ARMS}


def validate(stats,arms):
    calls=834*len(arms)
    fields=('calls','blank','sentinel','half','first_tie','length32','cap','cap_tie',
            'new_score','new_exact')
    assert set(stats)==set(fields)
    assert all(type(x) is int and 0<=x<=calls for x in stats.values())
    assert stats['calls']==calls and stats['blank']+stats['sentinel']+stats['half']<=calls
    assert stats['cap_tie']<=stats['cap']<=stats['length32']
    assert stats['cap_tie']<=stats['first_tie']
    assert stats['new_exact']<=stats['new_score']<=stats['sentinel']


def revise(rows,changes,stats,arms):
    """Apply a sparse, ordered list of numerical changes to a copy only."""
    validate(stats,arms)
    assert len(rows)==834 and len(changes)==stats['new_score']
    assert sum(sum(1 for x in r['score'] if x==.5) for r in rows)==stats['half']
    assert sum(sum(r['tie']) for r in rows)==stats['first_tie']
    assert sum(sum(r['cap']) for r in rows)==stats['cap']
    assert sum(sum(i*j for i,j in zip(r['cap'],r['tie'],strict=True)) for r in rows)==stats['cap_tie']
    assert sum(v[3] for v in changes)==stats['new_exact']
    prev=(-1,-1)
    for i,j,s,e in changes:
        assert type(i) is type(j) is int and 0<=i<834 and 0<=j<len(arms) and (i,j)>prev
        assert type(e) is int and e==int(s==1) and type(s) is float and .5<=s<=1
        assert rows[i]['score'][j]==rows[i]['exact'][j]==0
        rows[i]['score'][j]=s
        rows[i]['exact'][j]=e
        prev=i,j


def apply(z,pa,adjust):
    assert set(adjust)=={'digest','arms','counts','changes','accepted','records','version'}
    assert adjust['version']==1 and adjust['records']==834
    assert type(adjust['accepted']) is int and 0<=adjust['accepted']<=834
    assert adjust['digest']==dict(mix=dm.links.digest(z),execution=dm.links.digest(pa))
    assert set(adjust['counts'])==set(adjust['changes'])==set(ARMS)
    assert adjust['arms']=={k:list(v) for k,v in ARMS.items()}
    new,other=deepcopy(z),deepcopy(pa)
    for k,arms in ARMS.items():
        rows=new['rows'] if k=='mix' else [r[k] for r in other['rows']]
        revise(rows,adjust['changes'][k],adjust['counts'][k],arms)
    dm.validate(new)
    for r,p in zip(new['rows'],other['rows'],strict=True):
        assert r['group']==p['group']
        for a,b in dm.OVERLAP.items():
            i=dm.NAMES.index(a)
            j=execution.ARMS.index(b)
            for f in GRADES:
                if not r['changes']['text'][dm.PREVIOUS.index(a)]:
                    assert r[f][i]==p['live'][f][j]
    return new,other


def direction(v):
    if 'sim_lo' not in v:return 'unresolved'
    if v['sim_lo']>0:return 'positive'
    if v['sim_hi']<0:return 'negative'
    return 'unresolved'


def compare(primary,alternative):
    assert primary.keys()==alternative.keys()
    return {k:[direction(v),direction(alternative[k])] for k,v in primary.items()
            if direction(v)!=direction(alternative[k])}


def inputs(root):
    z=dm.read(root/dm.DATA.name/(dm.KEY+'.json.gz'))
    pa=execution.read(root/execution.DATA.name/'paeval3.json.gz')
    meta=dm.links.read(root/execution.DATA.name/'repeats.json.gz')
    return z,pa,meta


def report(root=dm.DATA.parent):
    if not __debug__:raise RuntimeError('assertions required')
    z,pa,meta=inputs(root)
    primary=dm.summary(z,root)
    adjust=dm.links.read(root/NAME)
    alt,prior=apply(z,pa,adjust)
    a={g:dm.assess(alt['rows'],meta,g) for g in GRADES}
    b={g:execution.scores(pa,g) for g in GRADES}
    c={g:execution.scores(prior,g) for g in GRADES}
    raw=gallery.calculate_from(z,meta,primary)
    replay=gallery.calculate_from(alt,meta,a)
    assert raw['counts']==replay['counts']
    shifts=dict(mix={g:compare(primary[g]['scores'],a[g]['scores']) for g in GRADES},
                execution={g:compare(b[g]['joint']['scores'],c[g]['joint']['scores']) for g in GRADES},
                gallery=compare(raw['analysis']['scores'],replay['analysis']['scores']))
    return dict(counts=adjust['counts'],accepted=adjust['accepted'],changes=shifts,
                mix=a,execution=dict(original=b,alternative=c),gallery=replay),raw


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=dm.DATA.parent)
    print(json.dumps(report(p.parse_args().data)[0],allow_nan=False,indent=2))
