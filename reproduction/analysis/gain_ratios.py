"""Check every measured width and repeat the comparison per unit of gain mass."""
import json
import math
import numpy as np
from . import recovery_across as a
from . import recovery_scales as s

LABELS=('f1','f2','f3','n1','n2','n3','n4')


def order(values,counts,groups):
    """Sufficient coefficient certificate or a single threshold witness, using Python integers."""
    unit=math.lcm(*(int(t) for t in counts))
    weights=unit//counts[groups]
    assert unit*len(counts)<2**52
    knots=sorted(set(values.ravel().tolist()+[1.])-set([0.]))
    layers=[]
    for t in knots:
        b,m,c,o=(values>=t).astype(int).transpose(2,0,1)
        gain=o*(1-b)
        g,G=map(int,gain@weights)
        h,H=map(int,(gain*(m-c))@weights)
        assert g>0 and G>0
        layers.append((g,h,G,H))
    single=[]
    count=0
    for i,(g,h,G,H) in enumerate(layers):
        single.append(H/G-h/g)
        for j in range(i+1):
            x,y,X,Y=layers[j]
            # Each entry appears twice after symmetrizing, including the diagonal here.
            count+=int(H*x+Y*g-h*X-y*G<=0)
    bad=[i for i,(g,h,G,H) in enumerate(layers) if H*g<=h*G]
    low=int(np.argmin(single))
    return dict(knots=len(knots),entries=len(knots)*(len(knots)+1)//2,
                nonpositive=count,nonpositive_diagonal=len(bad),
                verdict='positive' if not count else 'counterexample' if bad else 'unresolved',
                step_low=single[low],step_high=max(single),step_at_low=knots[low],
                witness=dict(zip(('g','h','G','H'),layers[low])),denominator=unit*len(counts))


def groups(key,field):
    src=s.retrieve(key)
    rows=src['examples']
    ix=np.asarray([t['group'] for t in rows],int)
    count=np.bincount(ix)
    assert len(count)==src['groups'] and count.min()>0
    weights=1./count[ix]
    def combine(x):return np.stack([np.bincount(ix,weights=q*weights) for q in x])
    x=np.array([[[r[field][s.marks.lookup(tag,h,r['slot'])] for h in 'BMCO']
                     for r in rows] for tag in LABELS],float)
    b,m,c,o=x.transpose((2,0,1))
    gain=combine(np.maximum(o-b,0))
    h=combine(np.maximum(np.minimum(m,o)-b,0)-np.maximum(np.minimum(c,o)-b,0))
    d=combine(m-c)
    assert np.all(np.abs(h)<=gain+1.e-14)
    return x,gain,h,d,ix,count


def inputs(base,field,paths):
    changes={};series={}
    for model in '37':
        key=base+model
        x,g,h,d,idx,count=groups(key,field)
        G=g.mean(axis=1)
        H=h.mean(axis=1)
        assert np.min(G)>0
        R=H/G
        for tag,start in zip(a.TAGS,(0,3)):
            label=key+'.'+tag
            take=[start,start+1,start+2,6]
            delta=R[-1]-R[start]
            arr=np.array([h[start],g[start],h[-1],g[-1]])
            influence=(h[-1]-R[-1]*g[-1])/G[-1]-(h[start]-R[start]*g[start])/G[start]
            width=192 if base=='kdeval' else 96
            cells={w:dict(width=(j+1)*width,gain=float(G[i]),on_gains=float(H[i]),
                          ratio=float(R[i]),overall=float(d[i].mean()),active=int((g[i]>0).sum()))
                   for j,i in enumerate(take) for w in [LABELS[i]]}
            changes[label]=arr,influence,delta
            for j,(l,r) in enumerate(zip(take[:-1],take[1:])):
                series[label+'.'+str(j+1)]=h[r]-h[l]
            share=delta*(G[-1]+G[start])*.5
            mass=(G[-1]-G[start])*(R[-1]+R[start])*.5
            a.p.close(share+mass,H[-1]-H[start])
            paths[label]=dict(levels=cells,ratio_component=float(share),mass_component=float(mass),
                              scales=order(x[[start,-1]],count,idx))
    return changes,series


def family(field,draws=a.TRIALS):
    assert field in ('score','exact') and draws>0 and draws%1000==0
    seeds=np.random.SeedSequence(a.SEED).spawn(4)
    paths={};ratio={};steps={}
    mx=np.zeros((2,draws))
    for base,n,seed in zip(a.BASES,a.SIZES,seeds,strict=True):
        paired,gaps=inputs(base,field,paths)
        values=np.stack([v[0] for v in paired.values()])
        influence=np.stack([v[1] for v in paired.values()])
        target=np.array([v[2] for v in paired.values()])
        sd=np.std(influence,axis=1)/math.sqrt(n)
        y=np.stack(list(gaps.values()))
        center=y.mean(axis=1)
        unit=np.std(y,axis=1)/math.sqrt(n)
        assert values.shape==(4,4,n) and y.shape==(12,n)
        assert np.min(sd)>1.e-14 and np.min(unit)>1.e-14
        singular=np.zeros(4,int)
        rng=np.random.default_rng(seed)
        for epoch in range(0,draws,1000):
            z=rng.integers(n,size=(1000,n))+n*np.arange(1000)[:,None]
            mult=np.bincount(z.ravel(),minlength=n*1000).reshape(1000,n).astype(float)
            h,g,H,G=(values@mult.T).transpose(1,0,2)
            bad=(g==0)|(G==0)
            singular+=bad.sum(axis=1)
            ratio_draw=H/np.where(G==0,1,G)-h/np.where(g==0,1,g)
            dev=np.abs(ratio_draw-target[:,None])/sd[:,None]
            dev[bad]=np.inf
            width_dev=np.abs(y@(mult-1.).T)/(unit[:,None]*n)
            slot=mx[:,epoch:epoch+1000]
            np.maximum(slot,np.vstack([dev.max(axis=0),width_dev.max(axis=0)]),out=slot)
        for i,k in enumerate(paired):
            ratio[k]=dict(estimate=float(target[i]),sd=float(sd[i]),singular=int(singular[i]))
        for i,k in enumerate(gaps):steps[k]=dict(estimate=float(center[i]),sd=float(unit[i]))
    def bands(data,values):
        c=float(np.quantile(values,.95,method='inverted_cdf'))
        assert math.isfinite(c)
        for u in data.values():
            u.update(low=u['estimate']-c*u['sd'],high=u['estimate']+c*u['sd'])
        return dict(critical=c,terms=data,positive=sum(z['estimate']>1.e-14 for z in data.values()),
                    zero=sum(abs(z['estimate'])<=1.e-14 for z in data.values()),
                    low_positive=sum(z['low']>0 for z in data.values()),
                    high_negative=sum(z['high']<0 for z in data.values()))
    assert len(ratio)==len(paths)==16 and len(steps)==48
    return dict(paths=paths,ratios=bands(ratio,mx[0]),adjacent=bands(steps,mx[1]),
                draws=draws,seed=a.SEED,singular_draws=int(np.isinf(mx[0]).sum()))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps({key:family(key) for key in ('score','exact')},indent=2))
