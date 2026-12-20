"""Compare recovery on matched receipt requests under three site priority rules."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from . import ri, mixed

GRADES=('score','exact')
RANKS=('RR','SS','GG')
TIMES=('f1','n1','n4')
CHANGES=('fixed','native')
SEED=261339
SIZE=1488
PAIRS=186
ROUTES={'RR':(1,0,0),'RR-SS':(1,-1,0),'RR-GG':(1,0,-1)}
LEVELS={'f1':(1,0,0),'n1':(0,1,0),'n4':(0,0,1),
        'fixed':(-1,0,1),'native':(0,-1,1)}


def collect(reader,folder=None):
    assert reader in ('3','7') and ri.TIMES==TIMES
    root=ri.DATA.parent if folder is None else Path(folder)
    z=ri.read(root/'ri'/f'ritrain{reader}.json.gz')
    prev=ri.reconcile(z,root)
    assert z['groups']==prev['groups']==PAIRS and len(z['examples'])==SIZE
    marker=[tuple(r[k] for k in ri.IDS) for r in z['examples']]
    assert len(set(marker))==SIZE
    assert marker==[tuple(r[k] for k in ri.IDS) for r in prev['examples']]
    # Distinct measured variables for every selected arm and setting within a bank.
    for s in (0,1):
        rcols=[ri.INDEX[t+'.'+a+('' if a=='B' else str(s))] for t,a in product(TIMES,'BMCO')]
        mcols=[mixed.index(t,p,a,s) for p,t,a in product(RANKS[1:],TIMES,'BMCO')]
        assert len(set(rcols))==12 and len(set(mcols))==24
    picked=mixed.select(prev)
    slot=np.array([r['slot'] for r in z['examples']])
    def data(field):
        bank=np.asarray([r[field] for r in z['examples']],dtype=np.int64)
        rr=[]
        for t in TIMES:
            selected=ri.split_arms(bank,slot,t)
            rr.append([selected[a] for a in 'BMCO'])
        mm=[[[picked[t,p,a][field] for a in 'BMCO'] for t in TIMES] for p in RANKS[1:]]
        values=np.array([rr,*mm],dtype=np.int64)
        assert values.shape==(3,3,4,SIZE) and np.isin(values,[0,1]).all()
        return values
    return marker,{g:data(g) for g in GRADES},data('tie')|data('cap')


def decompose(grades):
    b,m,c,o=grades.transpose(2,0,1,3)
    g=(1-b)*o
    d=m-c
    h=d*g
    stay=g[:,:2]*g[:,2:]
    same=stay*(d[:,2:]-d[:,:2])
    rest=(1-g[:,:2])*h[:,2:]-(1-g[:,2:])*h[:,:2]
    assert np.array_equal(same+rest,h[:,2:]-h[:,:2])
    return g,d,h,stay,same,rest


def extrema(grades,free):
    """Take exact extrema independently for each distinct four-arm recording."""
    lo=np.full(grades.shape[:2]+grades.shape[3:],2)
    hi=-lo
    for row in product((0,1),repeat=4):
        b,m,c,o=row
        feasible=np.all((grades==np.asarray(row)[None,None,:,None])|(free==1),axis=2)
        val=(1-b)*o*(m-c)
        lo[feasible]=np.minimum(lo[feasible],val)
        hi[feasible]=np.maximum(hi[feasible],val)
    assert (lo<=hi).all()
    return lo,hi


def describe(grades,free):
    g,d,h,stay,same,rest=decompose(grades)
    metrics={}
    for i,p in enumerate(RANKS):
        levels={}
        for j,t in enumerate(TIMES):
            z=grades[i,j]
            a=free[i,j]
            den=int(g[i,j].sum())
            net=int(h[i,j].sum())
            counts=np.bincount((2*z[1]+z[2])[g[i,j]==1],minlength=4)
            cells=dict(zip(('neither','C_only','M_only','both'),map(int,counts),strict=True))
            assert sum(cells.values())==den and cells['M_only']-cells['C_only']==net
            levels[t]=dict(h=net,g=den,r=net/den if den else None,outcomes=cells,
                           overall=int(d[i,j].sum()),totals=dict(zip('BMCO',map(int,z.sum(1)))),
                           flagged=int(a.sum()),affected=int(a.any(0).sum()))
        changes={}
        for j,t in enumerate(CHANGES):
            x,y=h[i,j],h[i,2]
            changes[t]=dict(common=int(stay[i,j].sum()),shared=int(same[i,j].sum()),
                 others=int(rest[i,j].sum()),net=int((y-x).sum()),
                 forward=int(((x==-1)&(y==1)).sum()),reverse=int(((x==1)&(y==-1)).sum()))
        metrics[p]=dict(levels=levels,changes=changes)
    paired={}
    for i,p in enumerate(RANKS[1:],1):
        for j,t in enumerate(CHANGES):
            keep=stay[0,j]*stay[i,j]
            delta=(h[0,2]-h[0,j])-(h[i,2]-h[i,j])
            paired['RR-'+p+'.'+t]=dict(common=int(keep.sum()),shared=int(keep@delta),
                 rest=int((1-keep)@delta),net=int(delta.sum()))
    return metrics,paired


def terms(reader,grades,free):
    _,_,h,_,same,rest=decompose(grades)
    lo,hi=extrema(grades,free)
    assert np.all(lo<=h) and np.all(h<=hi)
    data={}
    limits={}
    for name,r in ROUTES.items():
        for level,t in LEVELS.items():
            k=reader+'.'+name+'.'+level
            coef=np.outer(r,t)[:,:,None]
            current=(coef*h).sum((0,1))
            data[k]=current
            limits[k]=dict(lower=int((coef*np.where(coef>0,lo,hi)).sum()),
                           upper=int((coef*np.where(coef>0,hi,lo)).sum()))
            assert limits[k]['lower']<=current.sum()<=limits[k]['upper']
        for j,level in enumerate(CHANGES):
            k=reader+'.'+name+'.'+level
            x=data[k+'.shared']=np.asarray(r)@same[:,j]
            y=data[k+'.others']=np.asarray(r)@rest[:,j]
            assert np.array_equal(data[k],x+y)
    assert len(data)==27 and len(limits)==15
    return data,limits


def bands(data,limits,draws=100000):
    assert draws%1000==0 and draws>0
    rng=np.random.Generator(np.random.PCG64(SEED))
    matrix=np.column_stack([v.reshape(PAIRS,8).sum(1) for v in data.values()])
    totals=matrix.sum(0)
    denom=matrix.std(0)*np.sqrt(PAIRS)
    active=matrix.max(0)!=matrix.min(0)
    assert active.any() and (denom[active]>0).all()
    error=np.empty(draws)
    for i in range(0,draws,1000):
        ids=rng.integers(PAIRS,size=(1000,PAIRS))
        cells=ids+PAIRS*np.arange(1000)[:,None]
        count=np.bincount(cells.ravel(),minlength=PAIRS*1000).reshape(1000,PAIRS)
        err=(count-1)@matrix
        error[i:i+1000]=(np.abs(err[:,active])/denom[active]).max(1)
    q=float(np.quantile(error,.95,method='inverted_cdf'))
    result={}
    for i,k in enumerate(data):
        v=int(totals[i])
        est=v/SIZE
        sd=float(denom[i])/SIZE
        a=dict(numerator=v,estimate=est,sd=sd,active=bool(active[i]),low=None,high=None)
        if active[i]:
            a.update(low=est-q*sd,high=est+q*sd)
        if k in limits:
            a.update(limits[k],adverse_low=limits[k]['lower']/SIZE,adverse_high=limits[k]['upper']/SIZE)
        result[k]=a
    return q,result


def evaluate(folder=None,draws=100000):
    if not __debug__:raise RuntimeError('enable assertions')
    src={m:collect(m,folder) for m in '37'}
    assert src['3'][0]==src['7'][0]
    obj={}
    for grade in GRADES:
        data,limits,points,paired={},{},{},{}
        for m,(_,a,b) in src.items():
            points[m],paired[m]=describe(a[grade],b)
            vals,cuts=terms(m,a[grade],b)
            data.update(vals)
            limits.update(cuts)
        assert len(data)==54 and len(limits)==30
        q,result=bands(data,limits,draws)
        obj[grade]=dict(seed=SEED,draws=draws,denominator=SIZE,critical=q,points=points,
                        intersections=paired,terms=result)
    return obj


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path)
    a=ap.parse_args()
    print(json.dumps(evaluate(a.data),indent=2,allow_nan=False))
