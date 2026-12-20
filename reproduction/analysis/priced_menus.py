"""At equal single-query visual appearances, can any selector over the measured menu win?"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from . import rates,rate_limits
from .matched_effects import bootstrap_counts,signature,DOMAINS
from .panels import intervals

SEED=261220
TERMS=('gain','M','C','O','dir','weight','all')
VALUES=('B','M','C','O','dir','weight','all','paid')


def levels(domain):
    assert domain in DOMAINS
    step,charge=(192,384) if domain=='mp' else (96,96)
    return [(j*step,charge) for j in range(1,5-charge//step)]


def compare(row,dataset,level,metric):
    x=row[metric]
    retained,charge=levels(dataset)[level]
    step=192 if dataset=='mp' else 96
    start=7*level
    target=7*((retained+charge)//step-1)
    assert 0<=start<target<=21
    mark=row['slot']
    def grade(j):
        return (0,x[j],1) if row['cap'][j] or row['tie'][j] else (x[j],)*3
    def choose(*idx):
        return tuple(map(max,zip(*(grade(start+j) for j in idx),strict=True)))
    v=dict(B=choose(0),M=choose(1+mark),C=choose(3+mark),O=choose(5+mark),
           dir=choose(5,6),weight=choose(0,1,2),all=choose(*range(7)),paid=grade(target))
    for i in range(3):
        assert v['all'][i]>=max(a[i] for k,a in v.items() if k!='paid')
        assert v['dir'][i]>=v['O'][i]
        assert v['weight'][i]>=max(v['B'][i],v['M'][i])
    out=[]
    for name in TERMS:
        a,b=(v['O'],v['B']) if name=='gain' else (v[name],v['paid'])
        out.append([a[0]-b[2],a[1]-b[1],a[2]-b[0]])
    return out,[v[k][1] for k in VALUES]


def matrices(data,metric='score'):
    examples=data['examples']
    dataset=data['dataset']
    names=[];table={};tests=[]
    gr=np.array([r['group'] for r in examples])
    def grouped(z):
        return np.stack([z[gr==j].mean(axis=0) for j in range(data['groups'])])
    for j,(k,p) in enumerate(levels(dataset)):
        deltas,raw=zip(*(compare(v,dataset,j,metric) for v in examples),strict=True)
        u=grouped(np.asarray(raw))
        v=np.asarray(deltas)
        h=grouped(v)
        assert np.all(h[:,:,0]<=h[:,:,1]) and np.all(h[:,:,1]<=h[:,:,2])
        a=h.mean(axis=0)
        record={key:float(point) for key,point in zip(VALUES,u.mean(axis=0),strict=True)}
        prefix=data['name']+'.'+str(k)
        for col,key in enumerate(TERMS):
            value=record['O']-record['B'] if key=='gain' else record[key]-record['paid']
            assert abs(value-a[col,1])<1.e-12
            r=v[:,col,1]
            table[prefix+'.'+key]=dict(cutoff=k,preview=p,difference=float(a[col,1]),
                     lower=float(a[col,0]),upper=float(a[col,2]),
                     direct=record['B' if key=='gain' else 'paid'],
                     action=record['O' if key=='gain' else key],
                     wins=int(sum(r>1.e-12)),ties=int(sum(abs(r)<=1.e-12)),losses=int(sum(r< -1.e-12)))
            names.append(prefix+'.'+key)
        tests.append(h[:,:,1])
    return names,np.column_stack(tests),table


def panel(extra=False,metric='score',readers='37'):
    assert readers in ('3','7','37') and metric in ('score','exact')
    cohorts={'cord':'c'} if extra else DOMAINS
    rng=np.random.SeedSequence(SEED).spawn(len(cohorts))
    names=[];details={};obs=[];boot=[];inputs={}
    for (corpus,mark),seed in zip(cohorts.items(),rng,strict=True):
        ref=None;blocks=[]
        for reader in readers:
            key='rktrain'+reader if extra else 'k'+mark+'eval'+reader
            path=rates.DATA.parent/('receipts' if extra else 'limits')/(key+'.json.gz')
            src=rate_limits.read(path)
            assert src['dataset']==corpus
            assert (src['groups'],len(src['examples']))==((186,1488) if extra else rates.SIZES[rates.DOMAINS.index(corpus)])
            inputs[key]=sha256(path.read_bytes()).hexdigest()
            if ref is not None:assert ref==signature(src)
            ref=signature(src)
            labels,columns,table=matrices(src,metric)
            names.extend(labels);details.update(table);blocks.append(columns)
        mat=np.column_stack(blocks)
        freq=bootstrap_counts(len(mat),np.random.default_rng(seed))
        boot.append(freq@mat)
        obs.extend(mat.mean(0))
    assert len(names)==len(readers)*(21 if extra else 56)
    result=intervals(np.asarray(obs),np.column_stack(boot),names)
    signs=result['scores']
    reverse=[];ceiling=[]
    for key,terms in details.items():
        assert abs(terms['difference']-signs[key]['est'])<1.e-12
        signs[key].update(terms)
        if key.endswith('.gain') and signs[key].get('sim_lo',0)>0:
            base=key.rsplit('.',1)[0]
            if signs[base+'.O'].get('sim_hi',0)<0:reverse.append(base)
        if key.endswith(('.dir','.weight','.all')) and signs[key].get('sim_hi',0)<0:
            ceiling.append(key)
    return {**result,'inputs':inputs,'metric':metric,'readers':readers,'seed':SEED,
            'partition':'train' if extra else 'evaluation','accounting_reversal':reverse,
            'upper_below_direct':ceiling}


def display(obj):
    print(obj['partition'],obj['metric'],len(obj['scores']),'comparisons')
    for key,x in obj['scores'].items():
        print(key,*[round(100*x[z],3) if z in x else None for z in ('est','sim_lo','sim_hi','lower','upper')])
    print('Accounting reversal',obj['accounting_reversal'])
    print('Statistically lower ceilings',obj['upper_below_direct'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extra',action='store_true')
    p.add_argument('--literal',action='store_true')
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    obj=panel(args.extra,'exact' if args.literal else 'score')
    if args.full:print(json.dumps(obj,allow_nan=False))
    else:display(obj)

