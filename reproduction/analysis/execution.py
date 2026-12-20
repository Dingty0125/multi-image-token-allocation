"""Paired cost measurements and a separate single-request scoring sensitivity analysis."""
from pathlib import Path
import argparse
import gzip
from hashlib import sha256
import json
import numpy as np
from .panels import resample,intervals

DATA=Path(__file__).resolve().parents[1]/'data'/'execution'
ARMS=('B384','S384','B576','S576','L576','B768','S768','L768','dense')
TERMS=('S384-B384','S576-B576','S768-B768','L576-B576','L768-B768','S576-L576','S768-L768','B768-dense')
CLOCK=('vision','template','selection','pack','prefill','decode')
FIELDS=('first_ms','four_ms','peak_added_mib')
SEEDS=(261223,261224)


def read(path):
    data=json.loads(gzip.decompress(path.read_bytes()))
    key=data['name']
    assert key in ('ptdev3','paeval3') and key+'.json.gz'==path.name and tuple(data['arms'])==ARMS
    rows=data['rows']
    assert (len(rows),data['groups'])==((32,32) if key=='ptdev3' else (834,173))
    if key=='ptdev3':
        assert tuple(data['clock'])==CLOCK
        for g,table in enumerate(rows):
            assert table['group']==g and len(table['arms'])==len(ARMS)
            for members in table['arms']:
                assert len(members)==4
                for sample in members:
                    assert len(sample['ns'])==6 and min(sample['ns'])>0
                    assert sample['peak']>=sample['base']>0 and sample['kv']>0
    else:
        assert sorted({r['group'] for r in rows})==list(range(173))
        for r in rows:
            assert len(r['same'])==9 and set(r['same'])<={0,1}
            for k in ('live','prior'):
                for col in ('score','exact','tie','cap'):
                    assert len(r[k][col])==9 and all(0<=v<=1 for v in r[k][col])
                    if col!='score':assert set(r[k][col])<={0,1}
    return data


def contrast(values):
    return np.stack([values[...,ARMS.index(left)]-values[...,ARMS.index(right)]
                     for left,right in (t.split('-') for t in TERMS)],axis=-1)


def comparison(block,labels,seed):
    assert block.ndim==2 and len(labels)==block.shape[1] and np.isfinite(block).all()
    values=block.mean(0)
    if np.ptp(block,axis=0).max()<=1.e-12:
        return dict(critical=None,scores={k:dict(est=float(v),se=0.) for k,v in zip(labels,values,strict=True)},
                    simultaneous=labels,draws=0)
    return intervals(values,resample(block,np.random.default_rng(seed)),labels)


def timing(data):
    """The field-order invariant is group, path, repetition, then stage."""
    assert data['name']=='ptdev3'
    rows=data['rows']
    def cube(fn):
        return np.asarray([[[fn(x) for x in xs] for xs in t['arms']] for t in rows],dtype=float)
    ms=cube(lambda x:x['ns'])/1.e6
    assert ms.shape==(32,9,4,6)
    metrics={k:ms[:,:,:,j] for j,k in enumerate(CLOCK)}
    metrics['first_ms']=ms[:,:,:,:5].sum(3)
    metrics['four_ms']=ms.sum(3)
    for field in ('peak','kv','base'):
        metrics[field+'_mib']=cube(lambda x:x[field])/2**20
    metrics['peak_added_mib']=metrics['peak_mib']-metrics['base_mib']
    for k in ('reader','preview','reader_text','preview_text'):
        metrics[k]=cube(lambda x:x[k])
    means={k:u.mean(2) for k,u in metrics.items()}
    arms={key:{k:float(x[:,i].mean()) for k,x in means.items()} for i,key in enumerate(ARMS)}
    names=[f+'.'+c for f in FIELDS for c in TERMS]
    mat=np.column_stack([contrast(means[f]) for f in FIELDS])
    assert mat.shape==(32,24)
    spread={}
    for f in FIELDS:
        spread[f]=dict(zip(ARMS,np.median(np.ptp(metrics[f],axis=2),axis=0).tolist(),strict=True))
    return dict(seed=SEEDS[0],groups=32,repetitions=4,calls=32*9*4,
                mean=arms,median_within_group_range=spread,
                joint=comparison(mat,names,SEEDS[0]),copies=data['copies'])


def scores(data,field):
    assert data['name']=='paeval3' and field in ('score','exact')
    rows=data['rows']
    group=np.array([r['group'] for r in rows])
    def mean(x):
        return np.stack([x[group==j].mean(0) for j in range(data['groups'])])
    values={};replay={}
    by_arm={a:{} for a in ARMS}
    for k in ('live','prior'):
        v=np.array([r[k][field] for r in rows],float)
        tie=np.array([r[k]['tie'] for r in rows],bool)
        cap=np.array([r[k]['cap'] for r in rows],bool)
        assert v.shape==tie.shape==cap.shape==(834,9)
        mu=mean(v).mean(0)
        values[k]=v
        replay[k]=mean(contrast(v))
        for j,n in enumerate(ARMS):
            by_arm[n][k]=dict(avg=float(mu[j]),ties=int(sum(tie[:,j])),caps=int(sum(cap[:,j])),
                             flagged=int(sum(tie[:,j]|cap[:,j])))
    drift=abs(values['live']-values['prior'])
    same=np.array([z['same'] for z in rows])
    assert not np.any((drift>1.e-12)&(same==1))
    for j,n in enumerate(ARMS):
        by_arm[n].update(string_changes=int((same[:,j]==0).sum()),grade_changes=int((drift[:,j]>1.e-12).sum()))
    g=replay['live']
    delta=g-replay['prior']
    labels=[name+'.'+term for name in ('live','change') for term in TERMS]
    joined=np.column_stack((g,delta))
    assert joined.shape==(173,16)
    return dict(seed=SEEDS[1],groups=173,requests=len(rows),calls=len(rows)*9,arms=by_arm,
                joint=comparison(joined,labels,SEEDS[1]))


def report(path):
    data=read(path)
    out=timing(data) if data['name']=='ptdev3' else dict(primary=scores(data,'score'),literal=scores(data,'exact'))
    return dict(input_sha256=sha256(path.read_bytes()).hexdigest(),**out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=['ptdev3','paeval3'])
    p.add_argument('--data',type=Path,default=DATA)
    a=p.parse_args()
    print(json.dumps(report(a.data/(a.key+'.json.gz')),indent=2,allow_nan=False))
