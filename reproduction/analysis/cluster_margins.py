"""Sharp endpoints from paired success summaries and all receipt-pair scores.

The discovery step uses a continuous or integer program. The checker needs only
integer arithmetic, enumeration on groups of eight, and a recorded certificate.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import lcm
from . import success_margins as g


def costs(t):
    return tuple(sum(x for x,b in zip(t,g.BITS) if b[i]*b[j])
                 for i,j in ((0,2),(1,2),(0,3),(1,3),(2,3)))


def fixed(t):
    return g.margins(t,1)


@lru_cache(None)
def masks(n,k):
    return tuple(sum(1<<i for i in a) for a in combinations(range(n),k))


@lru_cache(None)
def options(release):
    """Enumerate every joint assignment of M and C in one cluster."""
    z,y,w,x,b,o,m,c=release
    n=z+y+w+x
    assert n<=8 and w+x==b and y+x==o
    B=((1<<(w+x))-1)<<(z+y)
    G=((1<<y)-1)<<z
    O=G|(((1<<x)-1)<<(z+y+w))
    ans={}
    for left in masks(n,m):
        for right in masks(n,c):
            col=tuple(q.bit_count() for q in (B&left,O&left,B&right,O&right,left&right))
            d=(left&G).bit_count()-(right&G).bit_count()
            if (col,d) in ans:continue
            tab=g.counts(tuple(tuple((a>>i)&1 for a in (B,left,right,O)) for i in range(n)))
            assert costs(tab)==col and g.targets(tab)[0]==d and fixed(tab)==release
            ans[col,d]=tab
    return tuple((cost,d,t) for (cost,d),t in ans.items())


def total(seq):
    return tuple(map(sum,zip(*seq,strict=True)))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def check(groups,sign,proof):
    assert sign in (-1,1)
    trial=proof['table']
    assert len(groups)==len(trial) and all(fixed(p)==fixed(q) for p,q in zip(groups,trial))
    assert g.margins(total(groups),2)==g.margins(total(trial),2)
    assert proof['value']==g.targets(total(trial))[0]
    den=proof['denominator']
    price=proof['price']
    assert type(den) is int and den>0 and len(price)==5 and all(type(u) is int for u in price)
    upper=dot(price,costs(total(groups)))
    for t in groups:
        upper+=max(sign*d*den-dot(price,k) for k,d,_ in options(fixed(t)))
    assert upper//den==sign*proof['bound']>=sign*proof['value']
    assert proof['slack']==upper//den-sign*proof['value']
    return proof['slack']==0


def optimize(groups,sign):
    import numpy as np
    from scipy.sparse import csc_matrix
    from scipy.optimize import linprog,milp,LinearConstraint
    cols=[]
    for i,t in enumerate(groups):
        for price,net,alt in options(fixed(t)):
            cols.append((i,price,net,alt))
    n=len(groups)
    rhs=np.array((1,)*n+costs(total(groups)),dtype=int)
    mi,mj,mv=[],[],[]
    for j,(i,p,d,u) in enumerate(cols):
        for r,x in [(i,1),*enumerate(p,n)]:
            if x:mi.append(r);mj.append(j);mv.append(x)
    A=csc_matrix((mv,(mi,mj)),shape=(n+5,len(cols)))
    c=np.array([-sign*d for _,_,d,_ in cols])
    relax=linprog(c,A_eq=A,b_eq=rhs,method='highs')
    assert relax.success
    x=relax.x
    if np.max(np.abs(x-np.rint(x)))>1e-7:
        res=milp(c,integrality=1,constraints=LinearConstraint(A,rhs,rhs),options={'mip_rel_gap':0.})
        assert res.success
        x=res.x
    chosen=np.rint(x).astype(int)
    assert np.array_equal(A@chosen,rhs) and set(chosen)<={0,1}
    table=tuple(cols[j][-1] for j in np.flatnonzero(chosen))
    coeff=[F(-float(a)).limit_denominator(10000) for a in relax.eqlin.marginals[-5:]]
    den=lcm(*(p.denominator for p in coeff))
    pq=tuple(int(p*den) for p in coeff)
    value=g.targets(total(table))[0]
    boundnum=dot(pq,costs(total(groups)))+sum(max(sign*d*den-dot(pq,k)
          for k,d,_ in options(fixed(t))) for t in groups)
    limit=sign*(boundnum//den)
    proof=dict(value=value,bound=limit,slack=sign*(limit-value),
               denominator=den,price=pq,table=table)
    check(groups,sign,proof)
    return proof
