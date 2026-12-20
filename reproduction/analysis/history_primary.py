"""Ten planned comparisons, paired simultaneous intervals and exact adversarial flag ranges."""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse,json
import numpy as np
from .history_panel import Panel,WIDTHS,GRADES,N,G,DATA

SEED,DRAWS=261349,100000
NAMES=('predicted_copy','other_copy','joint_attenuation','physical_core','prefix')
# All raw effects below use half-grade units.
EFFECTS=(
    {'V0':2,'copyV0':-2},
    {'copyU1':2,'U1':-2},
    {'U1':2,'V0':-2,'copyU1':-2,'copyV0':2},
    {'F1':2,'F0':-2},
    {'UU0':1,'VV0':-1,'UU1':1,'VV1':-1})


def formula(j):
    scales=[1] if j<2 else [-1,1]
    terms={(k,name):weight*v for k,weight in zip(WIDTHS,scales) for name,v in EFFECTS[j].items()}
    keys=[(k,tag) for k in WIDTHS[:len(scales)] for tag in ('U0','V1')]
    assert not set(keys)&set(terms)
    return terms,keys


def evaluate(j,values):
    # Independent form for scalar enumeration and the observed grade arrays.
    def term(k):
        def q(name):return values[k,name]
        if j==0:return 2*(q('V0')-q('copyV0'))
        if j==1:return 2*(q('copyU1')-q('U1'))
        if j==2:return 2*((q('U1')-q('V0'))-(q('copyU1')-q('copyV0')))
        if j==3:return 2*(q('F1')-q('F0'))
        if j==4:return (q('UU0')+q('UU1'))-(q('VV0')+q('VV1'))
        raise ValueError('contrast')
    def g(k):return (1-values[k,'U0'])*values[k,'V1']
    if j<2:return g(96)*term(96)
    return g(96)*g(384)*(term(384)-term(96))


def family_range(j,x,flag):
    """Flagged calls range over both labels. Reused calls have one value per request."""
    terms,keys=formula(j)
    assert not set(terms).intersection(keys)
    lower,upper=0,0
    gmin,gmax=1,1
    for key in keys:
        g=x[key] if key[1]=='V1' else 1-x[key]
        gmin=gmin*np.where(flag[key],0,g)
        gmax=gmax*np.where(flag[key],1,g)
    for key,v in terms.items():
        lower=lower+np.where(flag[key],min(v,0),x[key]*v)
        upper=upper+np.where(flag[key],max(v,0),x[key]*v)
    return np.minimum(lower*gmin,lower*gmax),np.maximum(upper*gmin,upper*gmax)


def exhaustive(j,x,flag):
    # Take needed coordinates independently from the scalar expression.
    class Access:
        def __init__(self):self.keys=set()
        def __getitem__(self,k):self.keys.add(k);return 0
    identity=Access()
    evaluate(j,identity)
    tests=sorted(identity.keys)
    count=len(x[tests[0]])
    ok=np.empty((count,2),dtype=np.int64)
    assignments=0
    for i in range(count):
        values={a:int(x[a][i]) for a in tests}
        free=[a for a in tests if flag[a][i]]
        trials=[]
        for entries in product((0,1),repeat=len(free)):
            values.update(zip(free,entries,strict=True))
            trials.append(evaluate(j,values))
        ok[i]=(min(trials),max(trials))
        assignments+=len(trials)
    return ok,assignments


def one(panel,grade):
    x=panel.vector(grade)
    flags={key:panel.flagged(*key) for key in x}
    labels=[]
    values=[]
    limits=[]
    for j,name in enumerate(NAMES):
        y=evaluate(j,x)
        a,b=family_range(j,x,flags)
        assert np.all((a<=y)&(y<=b))
        reference,examined=exhaustive(j,x,flags)
        assert np.array_equal(reference[:,0],a) and np.array_equal(reference[:,1],b)
        labels.append(panel.model+'.'+name)
        values.append(y)
        limits.append(dict(numerator=int(y.sum()),lower=int(a.sum()),upper=int(b.sum()),
                           movable=int((b!=a).sum()),assignments=examined,
                           nonzero=int((y!=0).sum()),pairs=int(np.any(y.reshape(G,8)!=0,axis=1).sum())))
    return labels,np.stack(values,axis=1),limits


def bootstrap(blocks,n=DRAWS,seed=SEED):
    """Resample entire eight-question groups once for all readers, grades and contrasts."""
    assert blocks.ndim==2 and blocks.shape[0]==G and blocks.dtype==np.int64
    out=np.empty((n,blocks.shape[1]),np.int64)
    rng=np.random.Generator(np.random.PCG64(seed))
    for j in range(0,n,512):
        ids=rng.integers(G,size=(min(n-j,512),G))
        out[j:j+len(ids)]=blocks[ids].sum(axis=1)
    return out


def summarize(names,values,limits,draws):
    assert len(names)==len(limits)==len(set(names))==10
    assert draws.shape==(DRAWS,10) and values.shape==(N,10)
    estimates=values.sum(axis=0)
    # Work in signed half grades. All periods have the same full-panel denominator.
    differences=draws-estimates
    err=differences.std(0,ddof=1)
    live=(err>0)
    blocks=values.reshape(G,8,10).sum(axis=1)
    assert np.array_equal(live,np.ptp(blocks,axis=0)>0)
    factor=100/(2*N)
    critical=None
    if live.any():
        maxima=np.max(np.abs(differences[:,live]/err[live]),axis=1)
        critical=float(np.partition(maxima,94999)[94999])
        assert np.count_nonzero(maxima<critical)<95000<=np.count_nonzero(maxima<=critical)
    summary={}
    for j,(name,y,stats) in enumerate(zip(names,estimates,limits,strict=True)):
        assert y==stats['numerator']
        point=float(y*factor)
        item=dict(**stats,point=point,se=float(err[j]*factor),flag_min=stats['lower']*factor,
                  flag_max=stats['upper']*factor,observed='positive' if y>0 else 'negative' if y<0 else 'zero')
        if live[j]:
            half=critical*item['se']
            low=point-half
            high=point+half
            signed='positive' if low>0 else 'negative' if high<0 else 'open'
            item.update(lo=low,hi=high,sign=signed,meets=(signed=='positive' or (j%5==4 and signed=='negative')))
        else:item.update(sign='constant',meets=False)
        summary[name]=item
    return dict(critical=critical,estimates=summary)


def analyze(panels):
    assert [p.model for p in panels]==['3','7']
    assert all(np.array_equal(v,panels[1].meta[k]) for k,v in panels[0].meta.items())
    families=[]
    for g in GRADES:
        a,b=[one(p,g) for p in panels]
        families.append((a[0]+b[0],np.hstack([a[1],b[1]]),a[2]+b[2]))
    pooled=np.hstack([a[1] for a in families]).reshape(G,8,20).sum(axis=1)
    draws=bootstrap(pooled)
    return dict(seed=SEED,replicates=DRAWS,order=95000,requests=N,groups=G,units_per_grade=2,
                families={g:summarize(*family,draws[:,j*10:j*10+10])
                          for j,(g,family) in enumerate(zip(GRADES,families,strict=True))})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    args=parser.parse_args()
    result=analyze([Panel(j,args.data) for j in '37'])
    print(json.dumps(result,indent=2,allow_nan=False))
