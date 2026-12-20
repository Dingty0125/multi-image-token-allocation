"""Grade a shared orientation against actual balanced reads and two finite ceilings."""
from functools import lru_cache
from itertools import permutations
import numpy as np
from . import balanced_program as dp,bundle_policy as prior
from .orientation import near

CONTROLS=('spread','P','F','widen','extra','discard','two','fresh','base','wide')
ORIENTED=('ratio','one')
# A five-vector carries point, low and high for first-step and any-step sensitivity.
FLIP=[0,2,1,4,3]


def check(x):
    assert x.shape[-1]==5 and np.isfinite(x).all()
    assert (x[...,[1,3]]<=x[...,:1]+1.e-12).all() and (x[...,[2,4]]>=x[...,:1]-1.e-12).all()
    assert (x[...,3]<=x[...,1]+1.e-12).all() and (x[...,4]>=x[...,2]-1.e-12).all()
    return x


def weight(w,x):
    """Share every uncertain emission across terms, then take adverse endpoints."""
    v=np.asarray(w)[...,None]
    return np.where(v>=0,v*x,v*x[...,FLIP])


def minus(x,y):
    return check(x-y[...,FLIP])


def balanced_probability(plan,items,fixed):
    """Map an ordered width schedule to probabilities on the displayed columns."""
    n=len(plan)
    indices=np.array([items.index(j) for j in plan])
    table=np.eye(len(items))[indices]
    if fixed:table=np.repeat(table.mean(axis=0,keepdims=True),n,axis=0)
    return table


def probabilities(bits,orientation):
    """All non-oracle policies, formed before any correctness information."""
    assert np.isin(bits,[0,1]).all()
    bits=np.asarray(bits,int)
    n=len(bits)
    items=dp.menu(n)
    pair=(0,1) if orientation=='ratio' else (2,3)
    assert orientation in ORIENTED and bits.shape==(n,2)
    raw=prior.mix(bits,'s')
    bank={}
    def add(k,b=0,w=0,first=0,second=0,den=n):
        assert den>0 and np.all(b+w+first+second==den)
        q=bank[k]=np.zeros((n,4+len(items)))
        for i,v in zip((4,3+len(items),*pair),(b,w,first,second),strict=True):
            q[:,i]=v/den
        near(q[:,[4,3+len(items),*pair]],raw[k][:,:4])
        assert not raw[k][:,4:].any()
    short,long=bits.T
    add('share',first=long.sum(),second=n-long.sum())
    add('discard',b=n-1,first=long,second=1-long)
    add('base',b=n)
    add('wide',w=n)
    add('widen',b=n-1,w=1)
    add('fresh',first=long,second=1-long,den=1)
    if n==1:
        add('two',first=long,second=1-long)
    else:
        u=2*(n-1)*short+(n-2)*(short.sum()-short)
        add('two',first=u,second=n*(n-1)-u,den=n*(n-1))
    for key,plan in [('spread',dp.spread(n)),('extra',(96,96)+(0,)*(n-2) if n>=2 else (192,))]:
        result=bank[key]=np.zeros((n,4+len(items)))
        result[:,4:]=balanced_probability(plan,items,True)
    assert set(bank)=={'share',*CONTROLS}-{'P','F'}
    for z in bank.values():
        near(z.sum(1),1.)
        assert z.shape==(n,4+len(items)) and z.min()>=0 and z.max()<=1
    if n<=2:near(bank['extra'],bank['spread'])
    if n==1:near(bank['share'],bank['two'])
    if n==4:assert np.all(bank['spread'][:,4+items.index(48)]==1)
    for name in ('spread','widen','extra','base','wide'):assert not bank[name][:,:4].any()
    for name in ('share','two','fresh'):assert not bank[name][:,4:].any()
    return bank


def old_effects(bits,prior_boxes):
    """The ordinary historical table uses (384, 768, left, right) in this order."""
    n=len(bits)
    assert prior_boxes.shape==(n,4,3)
    x=prior_boxes[:,:,[0,1,2,1,2]]
    w=probabilities(bits,'ratio')
    return check(weight((w['share']-w['widen'])[:,[4,-1,0,1]],x).sum(axis=(0,1))/n)


@lru_cache(maxsize=8192)
def optimize(table,items):
    return dp.solve(table,items,nested=True,check=True)


@lru_cache(maxsize=8192)
def sensitivity(table,items):
    return dp.envelopes(table,items)


def ceilings(balanced):
    """Solve again after moving all uncertain balanced calls to each endpoint."""
    n=len(balanced)
    items=dp.menu(n)
    assert balanced.shape==(n,len(items),5)
    check(balanced)
    as_table=lambda j:tuple(map(tuple,balanced[:,:,j].tolist()))
    initial=as_table(0)
    control=optimize(initial,items)
    central=control['ceilings']['whole']
    sets=[central]
    for j in range(1,5):
        table=as_table(j)
        sets.append(central if table==initial else sensitivity(table,items))
    intervals={k:check(np.array([t[k]['cap']['score'] for t in sets])) for k in ('P','F')}
    assert np.all(intervals['P']<=intervals['F']+1e-12)
    return control,intervals


def expected_costs(prob,bits,extra_text,reader_text,len_by_arm,control):
    n=len(bits)
    items=dp.menu(n)
    assert len_by_arm.shape==(n,len(items)+4) and len(extra_text)==len(reader_text)==n
    assert (len_by_arm>=1).all() and (len_by_arm<=32).all()
    visual=np.array([384]*4+[384+2*j for j in items])
    fees=prior.costs(extra_text)
    assert all(type(v) is int and v>0 for v in reader_text)
    total={}
    widths={k:p for k,p in prob.items()}
    for tag in ('P','F'):
        o=control['ceilings']['whole'][tag]['cap']
        v=widths[tag]=np.zeros((n,4+len(items)))
        v[:,4:]=balanced_probability(o['path'],items,tag=='P')
    for key,p in widths.items():
        if key in ('P','F','spread'):
            sites=384*(n+1) if key=='spread' else control['ceilings']['whole'][key]['cap']['sites']
            d=dict(zip(prior.HEADS,[0,0,0,sites,sites,0.],strict=True))
        else:
            d=fees[key].copy()
        near(d['reader_visual'],(p@visual).sum())
        assert d['selector_visual']+d['reader_visual']==d['visual']
        if key in ('P','F'):
            assert 384*n<=d['visual']<=384*(n+1)
        d.update(requests=n,reader_text=sum(reader_text),generated=float((p*len_by_arm).sum()))
        total[key]=d
    return total


def evaluate(bits,orientation,grades,historical,control,bounds):
    assert np.isin(bits,[0,1]).all()
    bits=np.asarray(bits,int)
    n=len(bits)
    items=dp.menu(n)
    assert grades.shape==(n,4+len(items),5) and 0<=grades.min()<=grades.max()<=1
    check(grades)
    w=probabilities(bits,orientation)
    levels={k:float((v*grades[:,:,0]).sum()/n) for k,v in w.items()}
    for k in ('base','wide','spread','widen','extra'):near(levels[k],control[k])
    # Verify first-question and short-preview expectations against direct permutation sums.
    x,y=(grades[:,:2,0] if orientation=='ratio' else grades[:,2:4,0]).T
    short,long=bits.T
    share=np.where(long,x.mean(),y.mean())
    near(levels['share'],share.mean())
    near(levels['fresh'],np.where(long,x,y).mean())
    near(levels['discard'],(levels['fresh']+(n-1)*levels['base'])/n)
    if n>=2:
        i,j=np.asarray(list(permutations(range(n),2))).T
        choices=np.where(short,x,y)
        for u in (i,j):
            other=(y.sum()-y[i]-y[j])+short[u]*((x-y).sum()-(x-y)[i]-(x-y)[j])
            near(levels['two'],np.mean((choices[i]+choices[j]+other)/n))
    levels.update(earliest_min=float(share.min()),earliest_max=float(share.max()),
                  common_coin=float((x.mean()+y.mean())/2),common_best=float(max(x.mean(),y.mean())),
                  first=float(x.mean()),second=float(y.mean()))
    assert levels['earliest_min']<=levels['share']+1e-12<=levels['earliest_max']+2e-12
    effects={}
    focal=check(weight(w['share'],grades).sum(axis=(0,1))/n)
    for k in CONTROLS:
        if k in bounds:
            # Each oriented call has zero overlap with the balanced response table.
            effects[k]=minus(focal,bounds[k])
            levels[k]=float(bounds[k][0])
            for scope,prefix in [('old','old'),('anchor','anchor'),('whole','whole')]:
                t=control['ceilings'][scope][k]
                levels[prefix+'_'+k]=t['cap']['score']
                levels[prefix+'_'+k+'_exact']=t['exact']['score']
                levels[prefix+'_'+k+'_sites']=t['cap']['sites']/n
            near(levels[k],levels['whole_'+k])
        else:
            effects[k]=check(weight(w['share']-w[k],grades).sum(axis=(0,1))/n)
        near(effects[k][0],levels['share']-levels[k])
    original=old_effects(bits,historical)
    levels['historical_gap']=float(original[0])
    effects['change']=minus(effects['widen'],original)
    near(effects['change'][0],levels['share']-levels['widen']-levels['historical_gap'])
    return w,levels,effects
