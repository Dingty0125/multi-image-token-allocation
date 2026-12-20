"""Best use of at most j physical masks on four requests about a displayed pair of receipts."""
from itertools import combinations
from pathlib import Path
import argparse,json
import numpy as np
from . import ri
from .shared import minus
from .panels import intervals,resample
from .strength import flip
from .inference import holm

TAGS=('SS','SG','GS','GG')
SEED=261263
TERMS=('P-U1','U2-U1','U2-P','F-U2')


def optimum(binary):
    """Input (D displays, four questions, four actions, B independent score fields)."""
    assert binary.ndim==4 and binary.shape[1:3]==(4,4)
    assert np.all((binary==0)|(binary==1))
    n,_,_,fields=binary.shape
    U=np.zeros((n,5,fields),dtype=np.int32)
    for k in range(1,5):
        for subset in combinations(range(4),k):
            covering=binary[:,:,subset,:].max(axis=2).sum(axis=1)
            U[:,k]=np.maximum(U[:,k],covering)
    delta=np.diff(U,axis=1)
    assert np.all(delta>=0) and np.all(delta[:,1:]<=delta[:,:-1])
    assert np.array_equal(U[:,1],binary.sum(axis=1).max(axis=1))
    assert np.array_equal(U[:,4],binary.max(axis=2).sum(axis=1))
    return U


def budget(u,b):
    """Static assignment across displays in hindsight. No cache or throughput model."""
    assert u.ndim==2 and u.shape[1]==5 and np.all(u[:,0]==0)
    assert type(b) is int and 0<=b<=4*len(u)
    g=np.diff(u,axis=1)
    assert np.all(g>=0) and np.all(g[:,1:]<=g[:,:-1])
    ix=np.argsort(-g.ravel(),kind='stable')[:b]
    amount=np.bincount(ix//4,minlength=len(u))
    total=int(u[np.arange(len(u)),amount].sum())
    assert total==g.ravel()[ix].sum() and int(amount.sum())==b
    return total


def measures(physical,slot):
    """The P and Q policies use opposite display assignments of S and G."""
    assert physical.shape==(len(slot),4,3) and len(slot)%4==0
    assert np.all((slot==0)|(slot==1)) and (slot[::2]+slot[1::2]==1).all()
    assert np.all((physical[:,:,1]<=physical[:,:,0])&(physical[:,:,0]<=physical[:,:,2]))
    x=physical.reshape(-1,4,4,3)
    u=optimum(x)
    n=len(u)
    # Optimize one mask for each cue and its two polarities.
    cue=x.reshape(n,2,2,4,3).sum(2).max(2).sum(1)
    assert np.all((u[:,1]<=cue)&(cue<=u[:,2])&(u[:,2]<=u[:,4]))
    p=physical[np.arange(len(slot)),1+slot].reshape(n,4,3).sum(1)
    q=physical[np.arange(len(slot)),2-slot].reshape(n,4,3).sum(1)
    assert (p<=u[:,2]).all() and (q<=u[:,2]).all() and (p+q<=2*u[:,1]).all()
    assert np.array_equal(p-u[:,1],(p-cue)+(cue-u[:,1]))
    assert np.array_equal(p+q,x[:,:,1:3,:].sum((1,2)))
    assert np.array_equal(p-u[:,1],(u[:,2]-u[:,1])-(u[:,2]-p))
    effects=dict(zip(TERMS,[minus(p,u[:,1],-4,2),minus(u[:,2],u[:,1],0,2),
                            minus(u[:,2],p,0,4),minus(u[:,4],u[:,2],0,2)],strict=True))
    # Each additional selection covers at most two of the four requests beyond the best singleton.
    v=u[:,:,0]
    need=np.argmax(v==v[:,4:5],axis=1)
    dist=np.bincount(need,minlength=5).tolist()
    assert np.array_equal(need,np.count_nonzero(np.diff(v,axis=1),axis=1))
    stats=dict(displays=n,requests=n*4,uniform=v.sum(0).tolist(),
               flexible=[budget(v,n*j) for j in range(5)],
               minimal=dist,cue_common=int(cue[:,0].sum()),
               predicted_minus_cue=int((p-cue)[:,0].sum()),cue_minus_one=int((cue-u[:,1])[:,0].sum()),
               P=int(p[:,0].sum()),Q=int(q[:,0].sum()),
               beat=int((p[:,0]>v[:,1]).sum()),lost=int((p[:,0]<v[:,1]).sum()),
               same=int((p[:,0]==v[:,1]).sum()))
    assert all(a<=b for a,b in zip(stats['uniform'],stats['flexible'],strict=True))
    assert sum(dist)==n and sum(stats[k] for k in ['beat','lost','same'])==n
    return stats,effects


def collect(z,grade):
    key=z['name']
    assert key in ri.KEYS
    a=ri.triples(z,grade)
    slot=np.array([v['slot'] for v in z['examples']])
    assert len(slot)==1488
    detail={};cols={}
    for form in ri.FORMS:
        for k in ri.WIDTHS:
            tag=f'{key[-1]}.{form}.{k}'
            raw=a[:,[ri.INDEX[f'{form}.{k}.{t}'] for t in TAGS]]
            row,terms=measures(raw,slot)
            detail[tag]=row
            for t,v in terms.items():cols[tag+'.'+t]=v.reshape(186,2,3).sum(1)
    return detail,cols


def evaluate(data,grade,sensitivity=True):
    assert [z['name'] for z in data]==list(ri.KEYS)
    assert all(all(x[k]==y[k] for k in ri.IDS)
               for x,y in zip(data[0]['examples'],data[1]['examples'],strict=True))
    summaries={};columns={}
    for z in data:
        r,h=collect(z,grade)
        summaries.update(r);columns.update(h)
    names=list(columns)
    m=np.column_stack([v[:,0] for v in columns.values()])/8.
    assert m.shape==(186,32)
    flat=np.ptp(m,axis=0)==0
    report=intervals(m.mean(0),resample(m,np.random.default_rng(SEED)),names)
    report.update(seed=SEED,groups=len(m),grade=grade,totals=summaries,
                  descriptive=[k for k,x in zip(names,flat,strict=True) if x])
    for k,v in columns.items():
        a=report['scores'][k]
        obs,l,h=map(int,v.sum(0))
        assert l<=obs<=h and abs(obs-a['est']*1488)<1e-8
        assert (k in report['descriptive'])==('sim_lo' not in a)
        a.update(net=obs,worst=l,best=h)
    if sensitivity:
        perm=flip(m,names,SEED+1)
        perm['holm']=holm({k:1. if flat[j] else perm['p'][k] for j,k in enumerate(names)})
        for name in report['descriptive']:perm['p'][name]=perm['holm'][name]=None
        report['sign_flip']=perm
    report['above_common']={k:report['scores'][k+'.P-U1'].get('sim_lo',0)>0 for k in summaries}
    return report


def report(folder=None):
    root=ri.DATA if folder is None else folder/'ri'
    data=[ri.read(root/(key+'.json.gz')) for key in ri.KEYS]
    for z in data:ri.reconcile(z,folder)
    return {g:evaluate(data,g) for g in ('score','exact')}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path)
    print(json.dumps(report(parser.parse_args().data),indent=2,allow_nan=False))
