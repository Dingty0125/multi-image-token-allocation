"""Check the signed change on fixed supports and grades by resampling aligned groups."""
import json
from collections import Counter
from fractions import Fraction as F
import math
import numpy as np
from . import portable_panels as p

BASES=('kheval','kceval','kdeval','rktrain')
SIZES=(136,36,173,186)
TAGS=('fixed','native')
SEED=261323
TRIALS=100000


def conditional(values):
    """Width by request by arm grades. Clip the isolated answers to the interval of a gain."""
    b,m,c,o=values.transpose(2,0,1)
    def within(lo,hi,v):
        return np.maximum(np.minimum(v,hi)-lo,0)
    signed=within(b,o,m)-within(b,o,c)
    shared=[]
    for i in (0,1):
        lo=np.maximum(b[i],b[-1])
        hi=np.minimum(o[i],o[-1])
        effect=lambda k:within(lo,hi,m[k])-within(lo,hi,c[k])
        shared.append(effect(-1)-effect(i))
    return m-c,signed,np.stack(shared)


def threshold(y,weights):
    """Exact rational signs for every constant-threshold interval of the paired change."""
    assert y.shape[0]==2 and y.shape[2]==4 and len(weights)==y.shape[1]
    yb,ym,yc,yo=y.transpose((2,0,1))
    vals=[]
    # Use all score knots, including the empty-credit boundary at 1.
    for t in sorted(set(y.ravel().tolist())|{1.}):
        if t<=0:continue
        eff=((yb<t)&(yo>=t))*((ym>=t).astype(int)-(yc>=t).astype(int))
        delta=sum((int(k)*w for k,w in zip(eff[1]-eff[0],weights,strict=True) if k),F(0))
        vals.append([t,float(delta),int(delta>0)-int(delta<0)])
    change=math.fsum((t-last)*v for (t,v,z),last in zip(vals,[0.]+[q[0] for q in vals[:-1]],strict=True))
    return dict(integral=change,minimum=min(a[1] for a in vals),maximum=max(a[1] for a in vals),
                cutoffs=len(vals),at_one=vals[-1][1],signs=sorted(set(a[-1] for a in vals)))


def block(base,n,field):
    data={};paths={};control=None
    for reader in '37':
        k=base+reader
        src=(p.receipt_rates.read(p.receipt_rates.DATA/(k+'.json.gz')) if base=='rktrain' else
            p.rates.read(p.rates.DATA/(k+'.json.gz')))
        rows=src['examples']
        identity=[(v['group'],v['annotated'],v['slot']) for v in rows]
        if control is None:control=identity
        assert src['groups']==n and control==identity
        sel=np.asarray([v['slot'] for v in rows],int)
        idx=np.column_stack((np.zeros(len(sel),int),1+sel,3+sel,5+sel))
        terms=np.asarray([v[field] for v in rows],float).reshape(len(rows),7,7)
        y=np.take_along_axis(terms,idx[:,None,:],axis=-1)[:,[4,0,3],:].transpose((1,0,2))
        assert y.shape==(3,len(rows),4)
        groups=np.array([r['group'] for r in rows])
        count=Counter(groups.tolist())
        assert len(count)==n and sorted(count)==list(range(n))
        weights=[F(1,n*count[int(g)]) for g in groups]
        def mean(v):return np.bincount(groups,weights=v,minlength=n)/np.bincount(groups,minlength=n)
        all_effect,d,z=conditional(y)
        for i,h in enumerate(('f1','n1','n4')):
            data[k+'.'+h+'.all']=mean(all_effect[i])
            data[k+'.'+h+'.gain']=mean(d[i])
        for i,tag in enumerate(TAGS):
            stub=k+'.'+tag
            diff=d[2]-d[i]
            data[stub+'.change']=mean(diff)
            data[stub+'.shared']=mean(z[i])
            data[stub+'.composition']=mean(diff-z[i])
            b=paths[stub]=threshold(y[[i,2]],weights)
            p.close(b['integral'],mean(diff).mean())
    assert len(data)==24 and len(paths)==4
    return data,paths


def holm(values):
    pairs=sorted(values.items(),key=lambda entry:entry[1])
    out={};last=0
    for i,(key,v) in enumerate(pairs):
        last=max(last,min(1.,v*(len(pairs)-i)))
        out[key]=last
    return out


def family(field):
    assert field in ('score','exact')
    sets={'change':{},'components':{}}
    maxima={k:np.zeros(TRIALS) for k in sets}
    signed={}
    cuts={}
    bseeds=np.random.SeedSequence(SEED).spawn(4)
    fseeds=np.random.SeedSequence(SEED+1).spawn(4)
    for name,n,s,f in zip(BASES,SIZES,bseeds,fseeds,strict=True):
        series,paths=block(name,n,field)
        cuts.update(paths)
        ids=list(series)
        change=np.array([name.endswith('.change') for name in ids],bool)
        y=np.column_stack(list(series.values()))
        avg=y.mean(axis=0)
        scale=np.sqrt(((y-avg)**2).sum(axis=0))
        varying=np.ptp(y,axis=0)>1e-14
        rng=np.random.default_rng(s)
        for i in range(0,TRIALS,1000):
            a=1000
            draw=rng.integers(n,size=(a,n))+n*np.arange(a)[:,None]
            freq=np.bincount(draw.ravel(),minlength=n*a).reshape(a,n)
            diff=(freq-1.)@y
            for fam,keep in [('change',change),('components',~change)]:
                active=keep&varying
                values=np.max(np.abs(diff[:,active])/scale[active],axis=1)
                v=maxima[fam][i:i+a]
                np.maximum(v,values,out=v)
        for j,t in enumerate(ids):
            sets['change' if change[j] else 'components'][t]=dict(
                estimate=float(avg[j]),sd=float(scale[j]/n) if varying[j] else 0.,
                groups=n,positive=int((y[:,j]>1.e-14).sum()),negative=int((y[:,j]<-1.e-14).sum()))
        signs=np.random.default_rng(f)
        targets=y[:,change]
        norm=np.abs(targets.sum(axis=0))
        count=np.ones(len(norm),int)
        for i in range(0,TRIALS-1,1000):
            matrix=signs.integers(0,2,size=(min(1000,TRIALS-1-i),n))*2.-1.
            count+=(np.abs(matrix@targets)>=norm-1.e-12).sum(axis=0)
        signed.update({k:float(v/TRIALS) for k,v in zip(np.array(ids)[change].tolist(),count,strict=True)})
    assert len(sets['change'])==len(signed)==len(cuts)==16 and len(sets['components'])==80
    adj=holm(signed)
    result={'cutoffs':cuts,'seed':SEED,'draws':TRIALS}
    for fam,coords in sets.items():
        high=float(np.quantile(maxima[fam],.95,method='inverted_cdf'))
        for key,v in coords.items():
            v['low']=v['estimate']-high*v['sd'] if v['sd'] else None
            v['high']=v['estimate']+high*v['sd'] if v['sd'] else None
            if fam=='change':v.update(p=signed[key],holm=adj[key])
        result[fam]=dict(critical=high,active=sum(z['sd']>0 for z in coords.values()),
            strictly_above=sum(z['low'] is not None and z['low']>0 for z in coords.values()),
            above_zero=sum(z['estimate']>1e-14 for z in coords.values()),terms=coords)
    return result


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps({k:family(k) for k in ('score','exact')},indent=2))
