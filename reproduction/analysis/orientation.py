"""Extrema and question exchanges for a two-orientation menu.
The last axis always stores the estimate, lower grade and upper grade, in that order.
"""
from itertools import product
import numpy as np

NAMES=('coin','within','other','shared','capacity','paid')
LEVELS=('first','second','predicted','opposite','coin','shuffle','shared','full','paid')
PAIR_KINDS=('agree','differ','ambiguous')


def near(a,b):
    if not np.allclose(a,b,atol=1.e-12,rtol=1.e-12):raise ValueError('identity failed')


def bracket(a):
    assert a.shape[-1]==3 and np.isfinite(a).all()
    assert np.all(a[...,1]<=a[...,0]+1.e-12) and np.all(a[...,0]<=a[...,2]+1.e-12)
    return a


def values(x):
    y=np.asarray(x,float)
    return np.stack([y,y,y],axis=-1)


def linear(coef,bounds):
    """Multiply the interval and endpoint in one cell by its net coefficient."""
    c=np.asarray(coef)[...,None]
    return np.where(c>=0,c*bounds,c*bounds[...,[0,2,1]])


def gap_max(lo,hi):
    """Sharp maximum of min(total positive, total negative) on a box."""
    assert lo.ndim==hi.ndim==1 and np.all(lo<=hi)
    ambiguous=(lo<0)&(hi>0)
    pos=hi[lo>=0].sum()
    neg=-lo[hi<=0].sum()
    # On either side of zero, increasing the magnitude cannot lower the objective.
    # Only the sign remains to choose for intervals crossing zero.
    if not ambiguous.any():return min(pos,neg)
    ends=list(zip(lo[ambiguous],hi[ambiguous],strict=True))
    assert len(ends)<=17
    best=0.
    for seq in product(*ends):
        a=pos+sum(x for x in seq if x>=0)
        b=neg-sum(x for x in seq if x<0)
        best=max(best,min(a,b))
    return best


def capacity(d):
    """F minus U for each column, in points on the unit scale."""
    z,lo,hi=bracket(d).transpose(2,1,0)
    main=np.minimum(np.maximum(z,0).sum(1),np.maximum(-z,0).sum(1))
    lower=np.minimum(np.maximum(lo,0).sum(1),np.maximum(-hi,0).sum(1))
    upper=np.array([gap_max(a,b) for a,b in zip(lo,hi,strict=True)])
    return bracket(np.stack([main,lower,upper],axis=1)/d.shape[0])


def gallery(x,y,paid,h,target):
    """Arrays (inputs, menus, triples), plus one column of binary choices per preview."""
    n,m,t=x.shape
    assert t==3 and n>0 and x.shape==y.shape==paid.shape
    assert h.shape==(n,2) and target.shape==(n,) and np.isin(h,[0,1]).all()
    assert np.isin(target,[0,1,2]).all()
    for a in (x,y,paid):bracket(a)
    d=bracket(x+linear(-1,y))
    z=d[:,:,0]
    f=x[:,:,0]
    s=y[:,:,0]
    mean_f,mean_s=f.mean(0),s.mean(0)
    full=np.maximum(f,s).mean(0)
    shared=np.maximum(mean_f,mean_s)
    cap=capacity(d)
    near(full-shared,cap[:,0])
    levels=[]
    vectors=[]
    pieces=[]
    other_coef=[]
    num=np.zeros(3)
    # A partner always supplies the choice only. The outcome difference belongs to i.
    for r in range(2):
        choice=h[:,r]
        p=choice.mean()
        picked=np.where(choice[:,None],f,s)
        opposite=np.where(choice[:,None],s,f)
        coin=linear((choice-.5)[:,None],d).mean(0)
        within=linear((choice-p)[:,None],d).mean(0)
        weight=np.zeros(n)
        split=np.zeros((3,m))
        if n>1:
            for i in range(n):
                for j in range(n):
                    if i==j:continue
                    k=2 if 2 in (target[i],target[j]) else int(target[i]!=target[j])
                    c=(choice[i]-choice[j])/(n-1)
                    weight[i]+=c
                    split[k]+=c*z[i]/n
                    if not r:num[k]+=1/(n*(n-1))
            near(weight,(choice-p)*n/(n-1))
            pair_sum=sum((choice[i]-choice[j])*(z[i]-z[j])
                         for i in range(n) for j in range(i))
            near(pair_sum/(n*(n-1)),split.sum(0))
        other_coef.append(weight)
        other=linear(weight[:,None],d).mean(0)
        near(other[:,0],split.sum(0))
        # Relative to always choosing the second or first action. Their active input sets
        # are disjoint, so both adverse endpoints are attainable together, and likewise
        # for favorable ones.
        over_y=linear(choice[:,None],d).mean(0)
        over_x=linear((choice-1)[:,None],d).mean(0)
        over=np.minimum(over_y,over_x)
        near(over[:,0],picked.mean(0)-shared)
        assert np.all(over<=cap+1.e-12) and np.all(over<=within+1.e-12)
        assert np.all(cap>=-1.e-12) and np.all(cap<=.5+1.e-12)
        if n==1:near(cap,0.)
        cost=(np.where(choice[:,None,None],x,y)+linear(-1,paid)).mean(0)
        lev=np.stack((mean_f,mean_s,picked.mean(0),opposite.mean(0),(mean_f+mean_s)/2,
                      mean_s+p*(mean_f-mean_s),shared,full,paid[:,:,0].mean(0)),axis=1)
        near(lev[:,2]-lev[:,3],2*coin[:,0])
        near(lev[:,2]-lev[:,5],within[:,0])
        near(lev[:,2]-lev[:,-1],cost[:,0])
        if n>1:near(within*n/(n-1),other)
        levels.append(lev)
        pieces.append(split)
        vectors.append(np.stack((coin,within,other,over,cap,cost),axis=1))
    # These two comparisons share the same answer cells. Subtract coefficients first.
    delta=linear((other_coef[0]-other_coef[1])[:,None],d).mean(0)
    near(delta[:,0],vectors[0][:,2,0]-vectors[1][:,2,0])
    dh=h[:,0]-h[:,1]
    near((dh[:,None]*z).mean(0),levels[0][:,2]-levels[1][:,2])
    if n>1:near(delta[:,0],((dh-dh.mean())[:,None]*z).sum(0)/(n-1))
    near(num.sum(),float(n>1))
    return dict(effects=bracket(np.stack(vectors)),delta=bracket(delta),
                levels=np.stack(levels),categories=np.stack(pieces),mass=num)


def five(ordinary,pick):
    """Selected minus the best one of five common masks on the same gallery."""
    n,m,k,t=ordinary.shape
    assert t==3 and k==5 and pick.shape==(n,) and np.isin(pick,range(5)).all()
    chosen=np.arange(k)==pick[:,None]
    def gap(z):
        return z[np.arange(n),:,pick].mean(0)-z.mean(0).max(1)
    a,lo,hi=bracket(ordinary).transpose(3,0,1,2)
    lower=np.where(chosen[:,None,:],lo,hi)
    upper=np.where(chosen[:,None,:],hi,lo)
    return bracket(np.stack([gap(t) for t in (a,lower,upper)],axis=1))
