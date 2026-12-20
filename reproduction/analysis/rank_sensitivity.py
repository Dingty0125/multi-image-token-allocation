"""One additional simultaneous check across the paired full-denominator priority families."""
from pathlib import Path
import argparse,json
import numpy as np
from . import mixed,ri,display
from .matched_effects import bootstrap_counts
from .priced_precision import exact_sd

DRAWS=1000000
SEED=261265
SIZES=dict(direct=44,source=70,ordinary=48,split=30,word=80,display=32)
FIELDS=('observed','lower','upper')


def from_mixed(z,family,grade,sel):
    """Reproduce the adverse endpoints at group level, as integer net counts out of eight."""
    assert family in ('direct','source')
    obs,bounds=mixed.matrices(z,family,grade,sel)
    out={}
    for tag,terms in mixed.contrast_table(family).items():
        key=z['name'][-1]+'.'+tag
        h=np.zeros((1488,3),dtype=np.int64)
        for label,c in terms.items():
            rec=sel[label]
            marked=(rec['cap']|rec['tie']).astype(bool)
            values=rec[grade]*c
            h[:,0]+=values
            h[:,1]+=np.where(marked,min(c,0),values)
            h[:,2]+=np.where(marked,max(c,0),values)
        q=h.reshape(186,8,3).sum(1)
        assert np.array_equal(q[:,0],obs[key]*8)
        assert q[:,1:].sum(0).tolist()==bounds[key]
        out[key]=q
    return out


def assemble(data,history):
    assert [z['name'] for z in data]==list(ri.KEYS)
    assert [z['name'] for z in history]==list(mixed.KEYS)
    assert all(all(x[t]==y[t]==a[t]==b[t] for t in ri.IDS)
               for x,y,a,b in zip(*(v['examples'] for v in [*data,*history]),strict=True))
    grouped={}
    for grade in ('score','exact'):
        pieces={k:{} for k in SIZES}
        for z,h in zip(data,history,strict=True):
            selection=mixed.select(h)
            for k in ('direct','source'):pieces[k].update(from_mixed(h,k,grade,selection))
            for k,rows in ri.tables(z,h,grade)[0].items():pieces[k].update(rows)
            pieces['display'].update(display.collect(z,grade)[1])
        for k,n in SIZES.items():
            assert len(pieces[k])==n
            for label,v in pieces[k].items():
                assert v.shape==(186,3) and np.array_equal(v,np.rint(v))
                assert (v[:,1]<=v[:,0]).all() and (v[:,0]<=v[:,2]).all()
                grouped[grade,k,label]=v
    assert len(grouped)==608
    return grouped


def critical(values,draws=DRAWS,seed=SEED,chunk=512):
    """One standardization using population SD divided by square root of group count.

    Arrange all columns for a single endpoint together. The first block has observed values.
    The random indices are common to all columns. Track maxima without saving large sample arrays.
    """
    n,cols,parts=values.shape
    assert n>1 and cols>0 and parts==3 and chunk>0 and draws>1
    mat=values.transpose(0,2,1).reshape(n,3*cols).astype(np.float64)
    assert np.isfinite(mat).all()
    means=mat.mean(0)
    sd=exact_sd(mat)
    active=np.ptp(mat,axis=0)>0
    assert np.array_equal(active,sd>1.e-12)
    normalized=(mat-means)/np.where(active,sd,1)
    normalized[:,~active]=0
    stat=np.zeros((draws,2))
    rng=np.random.default_rng(seed)
    for start in range(0,draws,chunk):
        size=min(draws-start,chunk)
        freq=bootstrap_counts(n,rng,size)
        t=np.abs(freq@normalized)
        stat[start:start+size,0]=t.max(1)
        stat[start:start+size,1]=t[:,:cols].max(1)
    assert np.all(stat[:,0]>=stat[:,1])
    return stat,means.reshape(3,cols).T,sd.reshape(3,cols).T


def combine(grouped,draws=DRAWS,seed=SEED):
    assert draws>=10000
    keys=list(grouped)
    values=np.stack(list(grouped.values()),axis=1)/8.
    assert values.shape==(186,608,3)
    stats,means,sd=critical(values,draws,seed)
    cut={'first':np.quantile(stats[:10000],.95,axis=0),'full':np.quantile(stats,.95,axis=0)}
    results={}
    for j,(grade,kind,key) in enumerate(keys):
        q={}
        for i,t in enumerate(FIELDS):
            mu,s=map(float,(means[j,i],sd[j,i]))
            record=dict(est=mu,se=s,net=int(grouped[grade,kind,key][:,i].sum()))
            if s>1.e-12:
                for f,p in cut.items():
                    record[f]=[float(mu-p[0]*s),float(mu+p[0]*s)]
            q[t]=record
        def sign(field,idx,positive):
            return all(k in q[field] and ((q[field][k][idx]>0) if positive else (q[field][k][idx]<0))
                       for k in ('first','full'))
        v=int(sign('observed',0,True))-int(sign('observed',1,False))
        a=int(sign('lower',0,True))-int(sign('upper',1,False))
        q['direction']=v
        q['robust']=v if v==a else 0
        results.setdefault(grade,{}).setdefault(kind,{})[key]=q
    for grade in results:
        assert {k:len(x) for k,x in results[grade].items()}==SIZES
    return dict(seed=seed,draws=draws,groups=186,tests=608,columns=1824,
                critical={k:dict(overall=float(v[0]),measured=float(v[1])) for k,v in cut.items()},
                constant=int((sd<=1.e-12).sum()),by_grade=results)


def run(folder=None):
    root=ri.DATA if folder is None else folder/'ri'
    data=[ri.read(root/(key+'.json.gz')) for key in ri.KEYS]
    history=[ri.reconcile(z,folder) for z in data]
    for h in history:mixed.reconcile(h,folder)
    return combine(assemble(data,history))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path)
    print(json.dumps(run(p.parse_args().data),indent=2,allow_nan=False))
