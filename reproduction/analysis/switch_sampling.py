"""Exact finite-population moments and expected calls for four-request probes."""
from math import fsum,sqrt
import numpy as np
from . import four_requests as four
from .orientation import near

BUDGETS=(1,16,64)
PROPOSALS=('uniform','active','bound','cost')


def prepare(cases,pages):
    population=fsum(meta['mass'] for meta,t in cases if meta['n']>=2)
    assert population>0
    contents=[]
    stats=dict(groups=0,displays=0,inputs=0,full=0,own=0,full_extra=0,
               full_eligible=0,eligible=0,exact=0,exact_extra=0,selector_text=0)
    cursor=0;count=0
    for meta,tables in cases:
        n=meta['n']
        d=len(meta['galleries'])
        if n>=2:
            stats['full_eligible']+=n*d*pages
            stats['eligible']+=n*d
        if n<4:continue
        first=next(iter(tables.values()))
        long=first[-2]
        for t in tables.values():
            assert t[-2]==long and np.array_equal(t[2],first[2])
        info=four.design(long,pages)
        a=len(info['cost'])
        w=meta['mass']/population
        slice_=slice(cursor,cursor+a)
        contents.append((dict(meta,weight=w),tables,info,slice_,count))
        cursor+=a
        count+=n*pages*d
        stats['groups']+=1
        stats['displays']+=d
        stats['inputs']+=n*d
        stats['selector_text']+=int(first[2].sum())
        stats['exact']+=info['calls']
        stats['exact_extra']+=info['extra']
    stats['full']=count
    stats['own']=stats['inputs']
    stats['full_extra']=count-stats['own']
    stats['probes']=cursor
    stats['long_calls']=stats['inputs']
    stats['selector_rows']=pages*stats['inputs']
    stats['selector_visual']=384*stats['inputs']
    assert count==stats['inputs']*pages and stats['exact']>=stats['exact_extra']
    assert stats['exact']<=count and stats['exact_extra']<=stats['full_extra']
    w=np.empty(cursor)
    factor=np.empty(cursor)
    b=np.empty(cursor)
    own=np.zeros(count,bool)
    probe=[];query=[];requests=[]
    texts=[]
    for meta,tables,z,s,offset in contents:
        w[s]=meta['weight']/len(z['b'])
        factor[s]=float(four.factor(z['n']))
        b[s]=z['b']
        own[z['own']+offset]=True
        recipients,_=four.quartet(z['n'])
        requests.append(np.concatenate([recipients+j*z['n']+offset//pages for j in range(z['d'])],axis=1))
        texts.extend(next(iter(tables.values()))[2].ravel().tolist())
        probe.append(z['probes']+s.start)
        query.append(z['queries']+offset)
    if not contents:
        stats.update(active=0,mass=0.,active_mass=0.,upper_bound=0.,active_fraction=None)
        return stats,None,[]
    probe,query=np.concatenate(probe),np.concatenate(query)
    selection=np.concatenate(requests)
    assert selection.shape[0]==cursor and len(texts)==stats['inputs']
    assert sum(texts)==stats['selector_text'] and np.array_equal(np.unique(selection),np.arange(stats['inputs']))
    active=np.bincount(probe,minlength=cursor)>0
    assert np.array_equal(active,b>0)
    assert len(set(query))==stats['exact'] and len(set(query[~own[query]]))==stats['exact_extra']
    stats.update(active=int(active.sum()),mass=float(w.sum()),active_mass=float(w[active].sum()))
    u=w*factor*b**2
    stats['upper_bound']=float(u.sum())
    stats['active_fraction']=float(w[active].sum()/w.sum())
    arrays=dict(w=w,factor=factor,b=b,u=u,active=active,query=query,probe=probe,own=own,selection=selection,texts=np.asarray(texts))
    return stats,arrays,contents


def union(prob,k):
    """Expected distinct reads over k draws, with one physical execution per required call."""
    assert isinstance(k,int) and k>=1 and np.all((prob>=0)&(prob<=1.+1.e-12))
    q=np.minimum(prob,1.)
    chosen=(q==1)
    return float(chosen.sum()-np.expm1(k*np.log1p(-q[~chosen])).sum())


def proposals(a,prepaid=False):
    query,probe,own=(a[k] for k in ('query','probe','own'))
    active,u,w=(a[k] for k in ('active','u','w'))
    cost=np.bincount(probe,minlength=len(w))
    extra=np.bincount(probe[~own[query]],minlength=len(w))
    assert np.array_equal(cost>0,u>0) and np.array_equal(active,u>0)
    objective=float(u.sum())
    out={}
    resource=extra if prepaid else cost
    assert bool(np.all(resource[active]>0)) and np.all(2*extra>=cost)
    weights=[('uniform',w)]
    if not active.any():assert objective==0 and not query.size
    else:weights+= [('active',w*active),('bound',u),('cost',u/np.sqrt(np.maximum(resource,1)))]
    for k,z in weights:
        p=z/z.sum()
        near(p.sum(),1.)
        assert (p[active]>0).all()
        prob=np.bincount(query,weights=p[probe],minlength=len(own))
        near(prob.sum(),p@cost)
        near(prob[~own].sum(),p@extra)
        prices=dict(reader_calls=float(p@cost),additional=float(p@extra),
                    zero_mass=float(p[~active].sum()),max_contribution=float(np.max(u[active]/p[active],initial=0.)),
                    second_bound=float(np.sum(u[active]**2/p[active])))
        prices['product_bound']=prices['second_bound']*prices['additional' if prepaid else 'reader_calls']
        per_sample={}
        for size in BUDGETS:
            before=size*prices['reader_calls']
            after=size*prices['additional']
            cached=union(prob,size)
            more=union(prob[~own],size)
            assert 0<=more<=cached+1.e-12<=before+1.e-10 and more<=after+1.e-10
            if size==1:near([before,after],[cached,more])
            per_sample[str(size)]=dict(reads=before,reads_extra=after,cached=cached,cached_extra=more)
        prices['budgets']=per_sample
        out[k]=(p,prices)
    if not active.any():return out
    assert tuple(out)==PROPOSALS
    near(out['bound'][1]['max_contribution'],objective)
    optimum=float(np.sum(u*np.sqrt(resource))**2)
    near(out['cost'][1]['product_bound'],optimum)
    assert all(t['max_contribution']+1.e-14>=objective and t['product_bound']+1.e-14>=optimum for p,t in out.values())
    return out


def moments(x,p,prices):
    active=p>0
    assert not x[~active].any()
    positive=p[active]
    y=x[active]/positive
    target=float(x.sum())
    near(positive@y,target)
    second=float(positive@(y*y))
    spread=float(positive@((y-target)**2))
    near(second-target**2,spread)
    assert second<=prices['second_bound']+1.e-14
    assert y.max()<=prices['max_contribution']+1.e-14
    return dict(nonzero_probability=float(positive[y>0].sum()),max_contribution=float(y.max()),
                second=second,variance=spread,product=spread*prices['reader_calls'],
                product_extra=spread*prices['additional'],
                mse={str(k):spread/k for k in BUDGETS})


def evaluate(contents,arrays,laws,cell,metric,warm=None):
    w,factor,u=(arrays[k] for k in ('w','factor','u'))
    raw=np.empty_like(w)
    gallery=[]
    for meta,tables,z,s,_ in contents:
        raw[s],detail=four.measure(tables[cell],metric,z)
        gallery.append(dict(**meta,**detail))
    contribution=w*factor*raw
    assert (contribution>=0).all() and np.all(contribution<=u+1.e-15)
    def summed(k):return fsum(t[k]*t['weight'] for t in gallery)
    target=summed('variance')
    near(target,contribution.sum())
    assert target<=u.sum()+1.e-14 and (laws or target==0.)
    bounds={k:summed(k) for k in ('minimum','maximum','minimum_any','maximum_any')}
    assert bounds['minimum_any']<=target+1.e-15 and bounds['maximum_any']+1.e-15>=target
    return dict(variance=target,rms=sqrt(target),zero=sum(t['zero'] for t in gallery),
                changes=int(np.count_nonzero(raw)),chance=float(w[raw>0].sum()/w.sum()),
                peak=sqrt(float(raw.max())),peak_full=max(t['peak_full'] for t in gallery),
                prepaid={k:moments(contribution,p,z) for k,(p,z) in (warm or {}).items()},
                components={k:summed(k) for k in ('between','within')} if 'between' in gallery[0] else {},
                moments={k:moments(contribution,p,z) for k,(p,z) in laws.items()},
                galleries=gallery,**bounds)
