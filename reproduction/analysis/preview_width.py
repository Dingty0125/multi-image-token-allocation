"""Compare spending 192 additional visual positions on the preview or on the final reading."""
import argparse
from hashlib import sha256
import gzip
import json
import numpy as np
from . import panels,rates,rate_limits

DATA=rates.DATA.parent/'preview'
SEED=261221


def read(f):
    obj=json.loads(gzip.decompress(f.read_bytes()))
    assert obj['name']=='pweval3' and obj['groups']==173 and len(obj['examples'])==834
    for r in obj['examples']:
        assert all(r[k] in (0,1) for k in ('small','large','annotated','st','lt'))
        for tie,ix in [('st','small'),('lt','large')]:
            if r[tie]:assert r[ix]==0
        assert r['extra_text']>0 and r['extra_text']%2==0
    assert sorted(set(r['group'] for r in obj['examples']))==list(range(173))
    return obj


def comparisons(d,c,metric):
    """Compute point and adversarial endpoints, coupling a grade to itself."""
    assert (d['group'],d['large'],d['annotated'])==(c['group'],c['slot'],c['annotated'])
    assert metric in ('score','exact')
    out={}
    for i in (2,3,4):
        actions={'B':rate_limits.lookup('n'+str(i),'B',0),
                 'S':rate_limits.lookup('n'+str(i-1),'O',d['small'])}
        keys=['SB']
        if i>=3:
            actions.update(L=rate_limits.lookup('n'+str(i-2),'O',d['large']),
                           I=rate_limits.lookup('n'+str(i-2),'O',d['small']))
            keys+=['LB','SL','IL','SI']
        code=str(i*192)+'.'
        for a,b in keys:
            u,v=actions[a],actions[b]
            x,y=c[metric][u],c[metric][v]
            f=c['tie'][u] or c['cap'][u]
            g=c['tie'][v] or c['cap'][v]
            lo=(0 if f else x)-(1 if g else y)
            hi=(1 if f else x)-(0 if g else y)
            if u==v:
                assert x==y
                lo=hi=0
            assert lo<=x-y<=hi
            out[code+a+b]=(x-y,lo,hi,x,y)
        if i>=3:
            assert abs(out[code+'SL'][0]-out[code+'IL'][0]-out[code+'SI'][0])<1e-12
    return out


def build(decisions,data,metric):
    assert sorted(data)==['3','7']
    group=np.array([q['group'] for q in decisions])
    n=int(group.max())+1
    def mean(x):
        return np.stack([x[group==i].mean(axis=0) for i in range(n)])
    small,large,short_tie,large_tie,ref,extra=np.array(
        [[z[k] for k in ('small','large','st','lt','annotated','extra_text')] for z in decisions]).T
    targets=(small==ref).astype(int),(large==ref).astype(int)
    h=np.stack(targets,axis=1)
    sel=np.stack((targets[0]-targets[1],small!=large,short_tie),axis=1)
    meta=dict(correct=h.sum(0).tolist(),average=mean(h).mean(0).tolist(),
              changed=int(sel[:,1].sum()),ties=[int(short_tie.sum()),int(large_tie.sum())],
              extra_text=[int(extra.min()),float(extra.mean()),int(extra.max())],
              questions=len(group),groups=n)
    names=['page_change','disagree','short_tie']
    measures=[mean(sel)]
    evidence={}
    for m in sorted(data):
        src=data[m]
        assert src['name']=='kdeval'+m and src['dataset']=='mp' and src['groups']==n
        seq=[comparisons(d,c,metric) for d,c in zip(decisions,src['examples'],strict=True)]
        labels=list(seq[0])
        assert all(list(v)==labels for v in seq)
        vals=np.array([list(v.values()) for v in seq])
        av=mean(vals)
        avg=av.mean(0)
        for j,t in enumerate(labels):
            key=m+'.'+t
            names.append(key)
            dif,lo,hi,x,y=map(float,avg[j])
            assert abs(dif-x+y)<1.e-12
            evidence[key]=dict(lower=lo,upper=hi,first=x,second=y,
                 wins=int(sum(vals[:,j,0]>1.e-12)),losses=int(sum(vals[:,j,0]< -1.e-12)))
        measures.append(av[:,:,0])
    matrix=np.column_stack(measures)
    assert matrix.shape==(n,25)
    return names,matrix,evidence,meta


def report(path=DATA.parent):
    files=[path/'preview'/'pweval3.json.gz',*[path/'limits'/('kdeval'+m+'.json.gz') for m in '37']]
    rows=read(files[0])['examples']
    data={m:rate_limits.read(f) for m,f in zip('37',files[1:],strict=True)}
    out=dict(seed=SEED,inputs={f.stem:sha256(f.read_bytes()).hexdigest() for f in files})
    for key,metric in [('primary','score'),('literal','exact')]:
        names,matrix,details,sel=build(rows,data,metric)
        dist=panels.resample(matrix,np.random.default_rng(SEED))
        joint=panels.intervals(matrix.mean(0),dist,names)
        out[key]=dict(joint=joint,details=details,selector=sel)
    return out


if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA.parent)
    print(json.dumps(report(p.parse_args().data),indent=2,allow_nan=False))
