"""Combine read probabilities before bounding uncertain pairwise policy comparisons."""
from math import fsum
import numpy as np
from . import pairing_bounds as opt
from .arrival_stats import boxes
from .orientation import near

TERMS=tuple(key+'-'+base for key in opt.ENDPOINTS for base in opt.CONTROLS)
CHARGED=(*opt.ENDPOINTS,'uniform',*opt.CONTROLS)


def inputs(displays,reader,menu,pages):
    keys=[menu+str(j) for j in range(pages)]+['b384','b576','b768']
    d=len(displays)
    n=len(displays[0]['questions'])
    grades=np.empty((4,d,n,pages+3,5))
    lengths=np.empty((d,n,pages+3),int)
    selector=np.empty((d,n),int)
    prompt=np.empty((d,n),int)
    for v,g in enumerate(displays):
        assert len(g['questions'])==n
        for i,q in enumerate(g['questions']):
            entry=q['readers'][reader]
            selector[v,i]=q['selector_text']
            prompt[v,i]=entry['reader_text']
            for k,key in enumerate(keys):
                rows=entry['calls'][key]
                assert len(rows)==len(q['targets'])
                grades[:,v,i,k]=boxes(rows)
                lengths[v,i,k]=rows[0][2]
    assert prompt.min()>0 and selector.min()>0 and lengths.min()>=1 and lengths.max()<=32
    long=[[q['large'] for q in g['questions']] for g in displays]
    short=[[q['small'] for q in g['questions']] for g in displays]
    return grades,lengths,selector,prompt,long,short


def marginals(long,short,pages,witnesses):
    """One row per input, one column per physical call. Integrate all supplier coins."""
    n=len(long)
    eye=np.eye(pages+3)
    assert len(short)==n
    c=eye[long]
    single=eye[short]
    b,mid,w=(np.tile(eye[j],(n,1)) for j in (-3,-2,-1))
    s=(n%2)/n
    p={'balanced':mid,'short':single,
       'widen':(1-s)*(b+w)/2+s*mid,'discard':(1-s)*(c+b)/2+s*single}
    other=(c.sum(0)-c)/(n-1) if n>1 else c
    p['uniform']=(1-s)*(c+other)/2+s*single
    assert [v['singleton'] for v in witnesses]==list(opt.removals(n))
    for k in opt.ENDPOINTS:
        numerator=np.zeros_like(c)
        for row in witnesses:
            u=row['singleton']
            if u is not None:numerator[u]+=2*single[u]
            for i,j in row[k]:
                given=c[i]+c[j]
                numerator[i]+=given
                numerator[j]+=given
        p[k]=numerator/(2*len(witnesses))
    for v in p.values():
        assert (v>=0).all() and (v<=1).all()
        near(v.sum(1),1.)
    for k in opt.ENDPOINTS+('uniform',):
        for base in opt.CONTROLS:
            delta=p[k]-p[base]
            sign=positive(short,pages,base)
            assert np.all(delta[sign]>=-1.e-14) and np.all(delta[~sign]<=1.e-14)
    return p


def positive(short,pages,base):
    """All signs are weak inequalities. A short-selected slot has net weight at most zero."""
    assert base in opt.CONTROLS
    sign=np.zeros((len(short),pages+3),bool)
    sign[:,:pages]=True
    if base=='short':sign[np.arange(len(short)),short]=False
    return sign


def ledger(point,values,lengths,selector,prompt,long,short,witnesses):
    d,n,count=lengths.shape
    pages=count-3
    s=(n%2)/n
    probabilities=[marginals(h,u,pages,witnesses) for h,u in zip(long,short,strict=True)]
    price={}
    for key in CHARGED:
        prob=np.stack([p[key] for p in probabilities])
        near((values*prob).sum()/(n*d),point[key])
        published=(prob*np.array([384]*pages+[384,576,768])).sum()/d
        long_count=short_count=0
        if key=='short':short_count=n
        elif key not in ('balanced','widen'):
            short_count=n%2
            long_count=n//2
        calls=long_count+short_count
        tokens=384*long_count+192*short_count
        near(published+tokens,576*n)
        extra=float(selector.mean()*calls)
        if key in ('lower','upper','uniform','discard'):
            near(extra,float(selector.sum()/d*((1-s)/2+s)))
        price[key]=dict(inputs=n,selector_calls=calls,selector_rows=pages*calls,long_calls=long_count,
                        short_calls=short_count,reader_text=float(prompt.sum()/d),selector_text=extra,
                        reader_visual=round(float(published)),selector_visual=tokens,visual=576*n,
                        generated=float((lengths*prob).sum()/d))
    for k in ('lower','upper','uniform'):
        for col in price[k]:
            if col!='generated':near(price[k][col],price['discard'][col])
    return price


def corners(grades,short,kind,code):
    """A common adverse or favorable input table across all matchings for one comparator."""
    assert code in (1,2,3,4)
    good=code%2==0
    lo=1 if code<=2 else 3
    direction=np.stack([positive(row,grades.shape[2]-3,kind) for row in short])
    return np.where(direction==good,grades[...,lo+1],grades[...,lo])


def bands(grades,long,short):
    point=grades[...,0]
    levels,effects,proof=opt.solve(point,long,short,audit=True)
    rows={k:[v] for k,v in effects.items()}
    memo={point.tobytes():effects}
    for code in range(1,5):
        for group in [('balanced','widen','discard'),('short',)]:
            z=corners(grades,short,group[0],code)
            signature=z.tobytes()
            if signature not in memo:memo[signature]=opt.solve(z,long,short)[1]
            for base in group:
                for arm in opt.ENDPOINTS:
                    key=arm+'-'+base
                    rows[key].append(memo[signature][key])
    out=np.array([rows[k] for k in TERMS])
    assert out.shape==(8,5)
    assert (np.diff(out[:,[3,1,0,2,4]],axis=1)>=-1.e-14).all()
    return levels,out,proof


def compute(data,metric):
    grades,lengths,selector,prompt,long,short=data
    levels,raw,witnesses=bands(grades[metric],long,short)
    prices=ledger(levels,grades[metric,...,0],lengths,selector,prompt,long,short,witnesses)
    for k,v in zip(TERMS,raw,strict=True):
        a,b=k.split('-')
        near(levels[a]-levels[b],v[0])
    return levels,raw,witnesses,prices
