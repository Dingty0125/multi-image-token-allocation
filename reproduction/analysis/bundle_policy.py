"""A fixed visual allowance for a set of questions on the same ordered pages."""
from itertools import permutations
import numpy as np
from .orientation import near,linear,bracket

# Each read chooses exactly one observed action. The auxiliary actions are reader-specific.
ACTIONS=('base','wide','first','second','split','single')
CORE=('discard','widen','two','base','fresh','wide','J1','J2')
LEDGER=('share','discard','widen','two','base','fresh','wide','extra')
HEADS=('calls','selector_rows','selector_visual','reader_visual','visual','selector_text')


def rules(model):
    assert model in ('3','7','s')
    return CORE+({'3':('split','single'),'7':('split',),'s':()}[model])


def mix(bits,model):
    """Read probabilities, integrating the random order. No annotation or grade arguments."""
    bits=np.asarray(bits)
    n=len(bits)
    assert n>=1 and bits.shape==(n,2) and np.isin(bits,[0,1]).all()
    short,long=bits.T
    share=long.mean()
    second=long if n==1 else (2*short+(n-2)*(short.sum()-short)/(n-1))/n
    out={}
    def add(key,p=0.,b=0.,w=0.,c=0.,e=0.):
        z=np.stack(np.broadcast_arrays(b,w,p,1-b-w-c-e-p,c,e,np.zeros(n))[:-1],axis=1)
        assert z.shape==(n,len(ACTIONS))
        assert z.min()>=-1.e-14 and z.max()<=1+1.e-14
        z=np.clip(z,0.,1.)
        near(z.sum(axis=1),1.)
        out[key]=z
    add('share',share)
    add('discard',long/n,1-1/n)
    add('widen',b=1-1/n,w=1/n)
    add('two',second)
    add('base',b=1.)
    add('fresh',long)
    add('wide',w=1.)
    for path in rules(model)[len(CORE):]:
        h=2/n if n>1 else 0.
        add(path,b=0 if n==1 else 1-h,w=int(n==1),c=h*(path=='split'),e=h*(path=='single'))
    return out


def costs(extra):
    """Exact visual charges per gallery, plus expected extra selector text positions."""
    n=len(extra)
    assert n>0 and all(type(x) is int and x>0 and x%2==0 for x in extra)
    out={}
    def add(key,q,selector,reader):
        assert 0<=q<=n and q*192<=selector<=q*384
        assert selector+reader==384*(n+1 if key in ('share','discard','widen','two','extra') else n if key=='base' else 2*n)
        out[key]=dict(zip(HEADS,[q,2*q,selector,reader,selector+reader,q*sum(extra)/n],strict=True))
    add('share',1,384,384*n)
    add('discard',1,384,384*n)
    add('widen',0,0,768+384*(n-1))
    add('two',min(2,n),384,384*n)
    add('base',0,0,384*n)
    add('fresh',n,384*n,384*n)
    add('wide',0,0,768*n)
    add('extra',0,0,2*576+384*(n-2) if n>=2 else 768)
    assert tuple(out)==LEDGER
    return out


def replace(grades,k):
    """Mean grade ceiling after replacing at most k baseline grades by ones."""
    y=bracket(grades)
    n=len(y)
    assert y.ndim==2 and n>0 and y.min()>=0 and y.max()<=1
    assert type(k) is int and k>=0
    count=min(k,n)
    top=np.sort(y,axis=0)[count:]
    z=(count+top.sum(0))/n
    near(z,1-np.sort(1-y,axis=0)[:n-count].sum(0)/n)
    return bracket(z)


def check(bits,M,levels):
    """Sum over initial requests and initial pairs independently of the marginals."""
    n=len(bits)
    idx=np.arange(n)
    base,wide,x,y=M[:,:4].T
    short,long=bits.T
    z=x-y
    mean=lambda x:float(np.mean(x))
    first=np.where(long,x,y)
    overall=base.sum()
    share=np.where(long,mean(x),mean(y))
    near(levels['share'],mean(share))
    near(levels['discard'],mean((overall-base+first)/n))
    near(levels['widen'],mean((overall-base+wide)/n))
    near(levels['fresh'],mean(first))
    near(levels['fresh']-levels['share'],mean(long*z)-mean(long)*mean(z))
    assert levels['share']<=max(mean(x),mean(y))+1.e-12
    assert levels['base']<=levels['J1']+1e-12<=levels['J2']+2.e-12<=1+3.e-12
    assert max(levels['discard'],levels['widen'])<=levels['J1']+1.e-12
    assert max(levels.get(k,0.) for k in ACTIONS[4:])<=levels['J2']+1.e-12
    if n>1:
        borrowed=mean(y+z*(long.sum()-long)/(n-1))
        near(levels['share'],(mean(first)+(n-1)*borrowed)/n)
        near(levels['share']-levels['discard'],(n-1)*(borrowed-mean(base))/n)
        near(levels['share']-levels['widen'],levels['share']-levels['discard']+(mean(first)-mean(wide))/n)
        pairs=np.asarray(list(permutations(idx,2)))
        u,v=pairs.T
        chosen=np.where(short,x,y)
        # If the coin picks the first of two uniformly ordered choices, the second
        # outcome has identical expectation by exchangeability. Check both.
        totals=[]
        for winner in (u,v):
            keep=y.sum()-y[u]-y[v]+short[winner]*(z.sum()-z[u]-z[v])
            totals.append((chosen[u]+chosen[v]+keep)/n)
        near(levels['two'],mean(totals))
        near(levels['two'],(2*mean(chosen)+(n-2)*mean(y+z*(short.sum()-short)/(n-1)))/n)
        for j,k in enumerate(ACTIONS[4:],4):
            if k in levels:
                alternative=M[:,j]
                near(levels[k],mean((overall+alternative[u]-base[u]+alternative[v]-base[v])/n))
    else:
        near(levels['two'],levels['share'])
        for k in ACTIONS[4:]:
            if k in levels:near(levels[k],levels['wide'])
    return dict(earliest_min=float(share.min()),earliest_max=float(share.max()),
                common_best=max(mean(x),mean(y)),common_coin=.5*(mean(x)+mean(y)))


def evaluate(bits,model,grades):
    n=len(bits)
    assert grades.shape==(n,len(ACTIONS),3)
    bracket(grades)
    assert grades.min()>=0 and grades.max()<=1
    choices=mix(bits,model)
    levels={key:float((a*grades[:,:,0]).sum()/n) for key,a in choices.items()}
    share=choices['share']
    totals=bracket(linear(share,grades).sum(axis=(0,1))/n)
    effects={}
    for key in rules(model):
        if key in choices:
            # Combine repeated coefficients first, with one uncertain grade per observed call.
            effects[key]=linear(share-choices[key],grades).sum(axis=(0,1))/n
        else:
            cap=replace(grades[:,0,:],int(key[1]))
            levels[key]=float(cap[0])
            effects[key]=totals+linear(-1.,cap)
        near(effects[key][0],levels['share']-levels[key])
        bracket(effects[key])
    levels.update(check(np.asarray(bits),grades[:,:,0],levels))
    return levels,effects
