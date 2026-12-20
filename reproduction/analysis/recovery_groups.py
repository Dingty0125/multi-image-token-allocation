"""Retrospective signed contributions per request, resampling complete image pairs."""
import json
import numpy as np
from . import response_totals as src

N=186
DRAW=100000
SEED=261320
SIZES=('f1','n1','n4')
FIELD=('score','exact')
METRICS=('all','gains','alternative','remaining')


def min_omitted(group):
    """Fewest whole-pair removals reaching or passing zero in the opposite direction."""
    assert len(group)>0 and np.issubdtype(np.asarray(group).dtype,np.integer)
    s=sum(int(x) for x in group)
    if s==0:return None,None
    costs=sorted((int(x)*(1 if s>0 else -1) for x in group),reverse=True)
    need=abs(s)
    reached=None
    for i,d in enumerate(costs[:-1],1):
        need-=d
        if need<=0 and reached is None:reached=i
        if need<0:return reached,i
    return reached,None


def compute(y,alternative):
    """Return request-level columns in the order fixed in the analysis note."""
    assert y.ndim==3 and y.shape[1:]==(3,4) and set(np.unique(y))<={0,1}
    assert alternative.shape==y.shape[:2] and alternative.dtype==np.bool_
    b,m,c,o=y.transpose(2,0,1)
    d=m-c
    gain=(1-b)*o
    z=d*gain
    row={}
    for i,k in enumerate(SIZES):
        terms=[d[:,i],z[:,i],z[:,i]*alternative[:,i],z[:,i]*(~alternative[:,i])]
        assert np.array_equal(terms[1],terms[2]+terms[3])
        row.update({k+'.'+tag:t for tag,t in zip(METRICS,terms,strict=True)})
    for i,k in enumerate(SIZES[:2]):
        row[k+'.change_all']=d[:,2]-d[:,i]
        row[k+'.change_gains']=z[:,2]-z[:,i]
        row[k+'.switch']=((z[:,i]==-1)&(z[:,2]==1)).astype(int)-((z[:,i]==1)&(z[:,2]==-1)).astype(int)
    assert len(row)==18
    return row


def membership(y):
    """Subdivide the width change by the two gain indicators. No resampling here."""
    b,m,c,o=y.transpose(2,0,1)
    g=((1-b)*o).astype(bool)
    index=2*m+c
    d=m-c
    delta=np.array([0,-1,1,0])
    assert np.array_equal(delta[index],d)
    out={}
    for i,tag in enumerate(('fixed','native')):
        both=g[:,i]&g[:,2]
        enter=~g[:,i]&g[:,2]
        leave=g[:,i]&~g[:,2]
        part=np.bincount(4*index[both,i]+index[both,2],minlength=16).reshape(4,4)
        assert part.sum()==both.sum()
        def effect(mask,k):
            return int(d[mask,k].sum())
        common=effect(both,2)-effect(both,i)
        assert common==int(np.sum((delta[None,:]-delta[:,None])*part))
        shift=effect(g[:,2],2)-effect(g[:,i],i)
        assert shift==common+effect(enter,2)-effect(leave,i)
        direct=2*int(part[1,2]-part[2,1])
        out[tag]=dict(common=int(both.sum()),lows=int(leave.sum()),highs=int(enter.sum()),
                      stable_low=effect(both,i),stable_high=effect(both,2),
                      shared=common,strict=direct,adjacent=common-direct,
                      leaving=-effect(leave,i),entering=effect(enter,2),net=shift,matrix=part.tolist())
    return out


def columns(field,partitions=None):
    assert field in FIELD
    out={}
    ref=None
    for model in '37':
        a=src.rates.read(src.rates.DATA/('rktrain'+model+'.json.gz'))
        b=src.strength.read(src.strength.DATA/('skytrain'+model+'.json.gz'))
        align=src.layouts.aligned(a,b)
        labels=src.obs.open_file('totals',model)
        orders=np.asarray(labels['membership']).reshape(N*8,2,3,4)
        assert labels['order']==list(SIZES) and labels['arms']=='BMCO'
        sig=[tuple(v[k] for k in ('group','display','prompt','slot','annotated','same_total')) for v in a['examples']]
        assert all(w[:3]==(i//8,i%8//4,i%4) for i,w in enumerate(sig))
        if ref is None:ref=sig
        assert sig==ref
        for h,(tag,panel) in enumerate([('original',a),('repeat',b)]):
            rows=[]
            for i,v in enumerate(panel['examples']):
                cols=[align[pt+'.'+(q if q=='B' else q+'14.'+str(v['slot']))][h]
                      for pt in SIZES for q in 'BMCO']
                assert [v['score'][p] for p in cols]==list(orders[i,h].ravel()&1)
                rows.append([v[field][p] for p in cols])
            y=np.asarray(rows,int).reshape(-1,3,4)
            if partitions is not None:partitions[model+'.'+tag]=membership(y)
            fields=compute(y,orders[:,h,:,0]==2)
            for key,z in fields.items():
                out[model+'.'+tag+'.'+key]=z.reshape(N,8).sum(axis=1)
    assert len(out)==72
    return out


def simulated(matrix,draws,seed):
    """Conditionally exact bootstrap SE. Simulate only the maximum multiplier."""
    n,k=matrix.shape
    assert n>1 and matrix.dtype.kind=='i' and np.max(np.abs(matrix))<=16
    active=np.ptp(matrix,axis=0)>0
    assert active.any()
    x=matrix[:,active].astype(float)
    total=x.sum(axis=0)
    scale=np.sqrt(((x-total/n)**2).sum(axis=0))
    rng=np.random.Generator(np.random.PCG64(seed))
    maxima=[]
    for i in range(0,draws,1000):
        b=min(1000,draws-i)
        keys=rng.integers(n,size=(b,n))+np.arange(b)[:,None]*n
        freq=np.bincount(keys.ravel(),minlength=b*n).reshape(b,n)
        assert np.all(freq.sum(axis=1)==n)
        maxima.append(np.abs((freq@x-total)/scale).max(axis=1))
    high=float(np.quantile(np.concatenate(maxima),.95,method='inverted_cdf'))
    assert np.isfinite(high)
    sd=np.zeros(k)
    sd[active]=scale/(8*n)
    return sd,high


def fit(field):
    partitions={}
    data=columns(field,partitions)
    mat=np.column_stack(list(data.values()))
    sd,crit=simulated(mat,DRAW,SEED)
    terms={}
    for (name,x),se in zip(data.items(),sd,strict=True):
        total=int(x.sum())
        n0,n1=min_omitted(x)
        avg=total/(8*N)
        entry=dict(net=total,mean=avg,groups_positive=int(sum(x>0)),groups_negative=int(sum(x<0)),
                   omit_to_zero=n0,omit_to_reverse=n1,sd=float(se),low=None,high=None)
        if se>0:entry.update(low=float(avg-crit*se),high=float(avg+crit*se))
        terms[name]=entry
    return dict(grade=field,partitions=partitions,draws=DRAW,seed=SEED,critical=crit,active=int(sum(sd>0)),
                groups=N,requests=N*8,terms=terms)


if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    print(json.dumps({g:fit(g) for g in FIELD},indent=2))
