"""Matched gain contributions under two independent choices of within-image priority."""
from itertools import product
import json
import math
import numpy as np
from . import geometric as geo,mixed

SEED=261330
ROUTES=('SS','SG','GS','GG')
TIMES=('f1','n1','n4')
# Rows run over SS, SG, GS and GG, multiplied by two to keep integer numerators.
CONTRAST={
    'SS':(2,0,0,0),'SG':(0,2,0,0),'GS':(0,0,2,0),'GG':(0,0,0,2),
    'SG-SS':(-2,2,0,0),'GS-SS':(-2,0,2,0),'GG-SS':(-2,0,0,2),
    'predicted':(1,1,-1,-1),'other':(1,-1,1,-1),'interaction':(2,-2,-2,2)}
SCHEDULE={'f1':(1,0,0),'n1':(0,1,0),'n4':(0,0,1),'fixed':(-1,0,1),'native':(0,-1,1)}
SIZE=8*186


def actions(reader,grade):
    assert reader in ('3','7') and grade in ('score','exact')
    z=mixed.read(mixed.DATA/('mxtrain'+reader+'.json.gz'))
    assert tuple(mixed.RANKS)==ROUTES and z['groups']==186
    pick=mixed.select(z)
    def grab(*fields):
        return np.array([[[np.logical_or.reduce([pick[t,k,h][f] for f in fields]).astype(int)
                           for h in 'BMCO'] for t in TIMES] for k in ROUTES])
    for d in (0,1):
        ids=[mixed.index(t,k,h,d) for k,t,h in product(ROUTES,TIMES,'BMCO')]
        assert len(ids)==len(set(ids))==48
    return grab(grade),grab('tie','cap'),[tuple(r[i] for i in mixed.IDS) for r in z['examples']]


def score(grades):
    b,m,c,o=grades.transpose(2,0,1,3)
    return (1-b)*o*(m-c)


def extreme(grades,free,upper):
    z=grades.copy()
    z[:,:,1][free[:,:,1]>0]=int(upper)
    z[:,:,2][free[:,:,2]>0]=int(not upper)
    better=z[:,:,1]>=z[:,:,2] if upper else z[:,:,1]<=z[:,:,2]
    z[:,:,0]=np.where(free[:,:,0],1-better.astype(int),z[:,:,0])
    z[:,:,3]=np.where(free[:,:,3],better,z[:,:,3])
    return score(z)


def points(grades,free):
    assert grades.shape==free.shape==(3,4,SIZE)
    cells={}
    masks=[]
    for t,(b,m,c,o),flags in zip(TIMES,grades,free,strict=True):
        good=(1-b)*o
        both=np.bincount((2*m+c)[good==1],minlength=4)
        labels=['neither','C_only','M_only','both']
        cts=dict(zip(labels,map(int,both),strict=True))
        denom=int(good.sum())
        h=cts['M_only']-cts['C_only']
        assert h==good@(m-c) and 0<denom==sum(cts.values())
        cells[t]=dict(h=h,g=denom,r=h/denom,outcomes=cts,overall=int(sum(m-c)),
                      totals=dict(zip('BMCO',map(int,grades[TIMES.index(t)].sum(axis=1)))),
                      flagged=int(flags.sum()),affected=int(np.any(flags,axis=0).sum()))
        masks.append(good*(m-c))
    paths={}
    for i,t in enumerate(('fixed','native')):
        ga=(1-grades[:,0])*grades[:,3]
        keep=ga[i]*ga[2]
        f=(masks[i]==-1)&(masks[2]==1)
        rev=(masks[i]==1)&(masks[2]==-1)
        change=masks[2]-masks[i]
        paths[t]=dict(common=int(keep.sum()),shared=int(keep@change),
                      others=int((1-keep)@change),net=int(sum(change)),
                      forward=int(f.sum()),reverse=int(rev.sum()))
    return dict(levels=cells,changes=paths)


def other(grade,sig):
    records=[geo.read(geo.DATA/('zxtrain'+k+'.json.gz')) for k in ('3','s')]
    geo.align(geo.baseline('train'),*records)
    result={}
    for src in records:
        assert [tuple(v[i] for i in mixed.IDS) for v in src['examples']]==sig
        def array(key):
            return np.array([[[r[key][geo.SELECT[r['slot']][t+'.'+h]]
                              for r in src['examples']] for h in 'BMCO'] for t in TIMES])
        result[src['name']]=points(array(grade),array('tie')|array('cap'))
    return result


def family(grade,draws=100000):
    data={};cols={};limits={};marker=None
    for reader in '37':
        grades,free,sig=actions(reader,grade)
        if marker is None:marker=sig
        assert sig==marker
        values=score(grades)
        lower=extreme(grades,free,False)
        upper=extreme(grades,free,True)
        assert (lower<=values).all() and (values<=upper).all()
        data[reader]={k:points(p,q) for k,p,q in zip(ROUTES,grades,free,strict=True)}
        for k,r in CONTRAST.items():
            for j,t in SCHEDULE.items():
                name=reader+'.'+k+'.'+j
                matrix=np.outer(r,t)
                def total(points):return np.einsum('ij,ijr->r',matrix,points)
                f=matrix[...,None]>0
                lo=total(np.where(f,lower,upper))
                hi=total(np.where(f,upper,lower))
                raw=total(values)
                assert (lo<=raw).all() and (raw<=hi).all()
                cols[name]=raw.reshape(186,8).sum(1)
                limits[name]=dict(lower=int(lo.sum()),upper=int(hi.sum()))
    assert len(cols)==100
    matrix=np.column_stack(list(cols.values()))
    center=matrix.sum(axis=0)
    spread=matrix.std(axis=0)*math.sqrt(186)
    assert np.min(spread)>0
    rng=np.random.default_rng(SEED)
    assert draws%1000==0
    errors=np.zeros(draws)
    for i in range(0,draws,1000):
        pick=rng.integers(186,size=(1000,186))
        counts=np.bincount((pick+np.arange(1000)[:,None]*186).ravel(),
                            minlength=186000).reshape(1000,186)
        errors[i:i+1000]=(np.abs((counts-1)@matrix)/spread).max(axis=1)
    critical=float(np.quantile(errors,.95,method='inverted_cdf'))
    denom=2*SIZE
    for i,name in enumerate(cols):
        u=limits[name]
        s=float(spread[i]/denom)
        x=float(center[i]/denom)
        u.update(numerator=int(center[i]),estimate=x,sd=s,low=x-critical*s,high=x+critical*s,
                 adverse_low=u['lower']/denom,adverse_high=u['upper']/denom)
    return dict(points=data,spatial_separate=other(grade,marker),seed=SEED,draws=draws,
                denominator=denom,critical=critical,terms=limits)


def secondary(grade,draws=100000):
    """Paired differences for a swap of the two priorities and for each part of the change."""
    influence={};estimates={};ratios={};pairs={};bounds={}
    def group(x):return x.reshape(186,8).mean(axis=1)
    def add(name,scores):
        estimates[name]=float(scores.mean())
        influence[name]=group(scores)-estimates[name]
    for reader in '37':
        grades,flags,_=actions(reader,grade)
        low=extreme(grades,flags,False)
        high=extreme(grades,flags,True)
        for time,t in enumerate(('fixed','native')):
            for j,k in enumerate(ROUTES):
                stub=reader+'.'+t+'.'+k
                b,m,c,o=grades[j].transpose(1,0,2)
                g=(1-b)*o
                d=m-c
                h=g*d
                a=g[time]*g[2]*(d[2]-d[time])
                add(stub+'.shared',a)
                add(stub+'.composition',h[2]-h[time]-a)
                name=stub+'.ratio'
                ratios[name]=np.stack([group(e) for e in [h[time],g[time],h[2],g[2]]])
                l,q,H,G=ratios[name]
                assert min(q.mean(),G.mean())>0
                left=l.mean()/q.mean()
                right=H.mean()/G.mean()
                estimates[name]=float(right-left)
                influence[name]=(H-right*G)/G.mean()-(l-left*q)/q.mean()
            prefix=reader+'.'+t+'.'
            for kind in ('shared','composition','ratio'):
                first=prefix+'SG.'+kind
                second=prefix+'GS.'+kind
                key=prefix+'swap.'+kind
                estimates[key]=estimates[first]-estimates[second]
                influence[key]=influence[first]-influence[second]
                if kind=='ratio':pairs[key]=(first,second)
            key=prefix+'swap.net'
            signed=score(grades)
            add(key,signed[1,2]-signed[1,time]-signed[2,2]+signed[2,time])
            bounds[key]=dict(adverse_low=float((low[1,2]-high[1,time]-high[2,2]+low[2,time]).mean()),
                             adverse_high=float((high[1,2]-low[1,time]-low[2,2]+high[2,time]).mean()))
    names=list(estimates)
    assert len(names)==len(influence)==64 and len(ratios)==16 and len(pairs)==4
    y=np.stack([influence[k] for k in names])
    sd=y.std(axis=1)/math.sqrt(186)
    assert sd.min()>0 and abs(y.sum(1)).max()<1.e-10
    batch=np.stack(list(ratios.values()))
    rng=np.random.default_rng(SEED)
    assert draws>0 and draws%1000==0
    errors=np.zeros(draws)
    for i in range(0,draws,1000):
        pick=rng.integers(186,size=(1000,186))
        count=np.bincount((pick+np.arange(1000)[:,None]*186).ravel(),minlength=186000).reshape(1000,186)
        deviation=y@(count-1.).T/186
        h,g,H,G=(batch@count.T).transpose(1,0,2)
        invalid=((g==0)|(G==0)).any(axis=0)
        vals=H/np.where(G==0,1,G)-h/np.where(g==0,1,g)
        exact=dict(zip(ratios,vals,strict=True))
        for m,(k,l) in pairs.items():exact[m]=exact[k]-exact[l]
        for k,x in exact.items():deviation[names.index(k)]=x-estimates[k]
        err=np.max(np.abs(deviation)/sd[:,None],axis=0)
        err[invalid]=np.inf
        errors[i:i+1000]=err
    c=float(np.quantile(errors,.95,method='inverted_cdf'))
    assert np.isfinite(c)
    cols={}
    for i,k in enumerate(names):
        v=estimates[k]
        cols[k]=dict(estimate=v,sd=float(sd[i]),low=float(v-c*sd[i]),high=float(v+c*sd[i]),**bounds.get(k,{}))
    return dict(terms=cols,critical=c,singular=int(np.isinf(errors).sum()),draws=draws,seed=SEED)


def report(grade):
    return dict(primary=family(grade),parts=secondary(grade))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps({k:report(k) for k in ('score','exact')},indent=2))
