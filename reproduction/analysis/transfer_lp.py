"""Small rational certificates for separable minimax problems with lower score constraints.

Each row is an input. Each action contains the vectors (floor surplus, diagnostic).
All coefficients are already weighted. An assignment supplies an action distribution
per row. Only the optional search routine needs NumPy and SciPy.
"""
from fractions import Fraction as F
from itertools import product
from math import prod


def check_rows(rows):
    assert rows and all(row for row in rows)
    k,m=map(len,rows[0][0])
    assert m>0
    for row in rows:
        for b,d in row:
            assert len(b)==k and len(d)==m
            assert all(type(v) in (int,F) for v in (*b,*d))
    return k,m


def minus(v,u):
    return tuple(x-y for x,y in zip(v,u,strict=True))


def dot(v,u):
    return sum((x*y for x,y in zip(v,u,strict=True)),F())


def pairwise(total,delta,scale=1):
    return tuple(tuple(t+scale*d for t,d in zip(x,y,strict=True))
                 for x,y in zip(total,delta,strict=True))


def change(option,anchor):
    return tuple(minus(u,v) for u,v in zip(option,anchor,strict=True))


def total_at(rows,anchor):
    k,m=map(len,rows[0][0])
    total=((F(),)*k,(F(),)*m)
    for row,t in zip(rows,anchor,strict=True):
        assert type(t) is int and 0<=t<len(row)
        total=pairwise(total,row[t])
    return total


def parse_mix(rows,anchor,extras):
    assert len(rows)==len(anchor)
    support={};left={}
    for i,t,x in extras:
        assert type(i) is type(t) is int and 0<=i<len(rows)
        assert 0<=t<len(rows[i]) and t!=anchor[i]
        assert type(x) is F and 0<x<1
        tlist=support.setdefault(i,[anchor[i]])
        assert t not in tlist
        tlist.append(t)
        left[i]=left.get(i,F(1))-x
        assert left[i]>0
    return support


def totals(rows,anchor,extras):
    parse_mix(rows,anchor,extras)
    total=total_at(rows,anchor)
    for i,t,x in extras:
        total=pairwise(total,change(rows[i][t],rows[i][anchor[i]]),x)
    return total


def dual(rows,y,a):
    """Any nonnegative prices and unit-mass diagnostic weights give a lower bound."""
    assert all(z>=0 for z in (*y,*a)) and sum(a)==1
    return sum((min(dot(a,d)-dot(y,b) for b,d in row) for row in rows),F())


def pure(rows,anchor,extras):
    """Enumerate deterministic choices in the one reported support."""
    support=parse_mix(rows,anchor,extras)
    k,m=map(len,rows[0][0])
    assert len(extras)<=k+m-1
    count=prod(map(len,support.values()))
    assert count<=2**(k+m-1)
    changes=[[(i,t,change(rows[i][t],rows[i][anchor[i]])) for t in allowed]
             for i,allowed in sorted(support.items())]
    start=total_at(rows,anchor)
    best=None;attaining=None;n=feas=nonpositive=negative=0
    for assignment in product(*changes):
        n+=1
        value=start
        for i,t,c in assignment:
            if t!=anchor[i]:value=pairwise(value,c)
        b,d=value
        if any(v<0 for v in b):continue
        feas+=1
        q=max(d)
        nonpositive+=int(q<=0)
        negative+=int(q<0)
        if best is None or q<best:
            best=q
            attaining=[[i,t] for i,t,c in assignment if t!=anchor[i]]
    assert n==count
    return dict(count=count,feasible=feas,nonpositive=nonpositive,negative=negative,
                best=None if best is None else str(best),replacements=attaining)


def certify(rows,anchor,extras,y,a):
    k,m=check_rows(rows)
    assert len(y)==k and len(a)==m and len(extras)<=k+m-1
    assert all(type(v) is F for v in (*y,*a))
    b,d=totals(rows,anchor,extras)
    assert all(z>=0 for z in b)
    lower=dual(rows,y,a)
    upper=max(d)
    assert upper>=lower
    return dict(lower=str(lower),upper=str(upper),surplus=list(map(str,b)),
                values=list(map(str,d)),exact=lower==upper,roundings=pure(rows,anchor,extras))


class System:
    """Select linearly independent rows, reducing at most k + m unknowns."""
    def __init__(self,n):
        self.n=n
        self.basis={}

    def add(self,row,rhs=0):
        assert len(row)==self.n
        r=list(map(F,row))+[F(rhs)]
        for j,v in self.basis.items():
            if r[j]:
                value=r[j]
                r=[x-value*y for x,y in zip(r,v,strict=True)]
        p=next((i for i,x in enumerate(r[:-1]) if x),None)
        if p is None:return False
        value=r[p]
        self.basis[p]=[x/value for x in r]
        return True

    def solution(self):
        if len(self.basis)<self.n:return None
        result=[F()]*self.n
        for p,v in reversed(self.basis.items()):
            result[p]=v[-1]-dot(v[:-1],result)
        return tuple(result)


def numerical(rows,order,presolve=True):
    import numpy as np
    from scipy import sparse
    from scipy.optimize import linprog
    k,m=check_rows(rows)
    n=len(rows)
    # Scale the weighted scores to stabilize rows from small components.
    actions=[(i,t) for i,seq in enumerate(order) for t in seq]
    idx=[i for i,_ in actions]
    block=np.array([[*[-float(x) for x in b],*map(float,d)]
                    for i,t in actions for b,d in (rows[i][t],)],dtype=float).T*n
    columns=len(actions)
    obj=np.zeros(columns+1)
    obj[-1]=1
    epi=np.array([0]*k+[-1]*m)
    ub=sparse.csc_matrix(np.column_stack((block,epi)))
    eq=sparse.csc_matrix((np.ones(columns),(idx,np.arange(columns))),shape=(n,columns+1))
    bounds=[(0,None)]*columns+[(None,None)]
    lp=linprog(obj,A_ub=ub,b_ub=np.zeros(k+m),A_eq=eq,b_eq=np.ones(n),
               method='highs-ds',bounds=bounds,
               options=dict(presolve=presolve,dual_feasibility_tolerance=1e-9,
                            primal_feasibility_tolerance=1e-9))
    if not lp.success:raise ArithmeticError(str(lp.message))
    x=[[0.]*len(row) for row in rows]
    for (i,t),v in zip(actions,lp.x[:-1],strict=True):x[i][t]=float(v)
    prices=tuple(-float(v) for v in lp.ineqlin.marginals)
    residual=tuple(float(v)/n for v in lp.ineqlin.residual)
    return x,prices,residual


def primal(rows,lp,tol):
    """Use one anchor per input and solve only for the other supported weights."""
    k,m=map(len,rows[0][0])
    x,y,slack=lp
    anchor=tuple(max(range(len(r)),key=r.__getitem__) for r in x)
    pairs=[(i,t) for i,r in enumerate(x) for t,v in enumerate(r) if t!=anchor[i] and v>tol]
    if len(pairs)>k+m-1:return
    values=total_at(rows,anchor)
    if not pairs:
        if all(v>=0 for v in values[0]):yield anchor,()
        return
    deltas=[change(rows[i][t],rows[i][anchor[i]]) for i,t in pairs]
    # At a vertex these unknowns, plus the epigraph, are determined by
    # tight floors and ties among the largest diagnostic sums.
    size=1+len(pairs)
    for priority in (lambda j:(-y[j],abs(slack[j])),lambda j:(abs(slack[j]),-y[j])):
        eq=System(size)
        for j in sorted(range(k+m),key=priority):
            g=int(j>=k);r=j-k*g
            eq.add([z[g][r] for z in deltas]+[-g],-values[g][r])
            if len(eq.basis)==size:break
        sol=eq.solution()
        if sol is None:continue
        left={}
        for (i,t),u in zip(pairs,sol[:-1],strict=True):left[i]=left.get(i,F(1))-u
        if min(sol[:-1])<=0 or min(left.values())<=0:continue
        extras=tuple((*p,u) for p,u in zip(pairs,sol[:-1],strict=True))
        b,d=totals(rows,anchor,extras)
        if all(v>=0 for v in b) and max(d)==sol[-1]:yield anchor,extras


def prices_for(rows,anchor,extras,numeric):
    k,m=map(len,rows[0][0])
    s=k+m
    b,d=totals(rows,anchor,extras)
    eye=[tuple(int(i==j) for j in range(s)) for i in range(s)]
    def costs(i,t):
        db,dd=change(rows[i][t],rows[i][anchor[i]])
        return (*[-v for v in db],*dd)
    eq=System(s)
    eq.add((0,)*k+(1,)*m,1)
    for p,v in enumerate((*b,*[max(d)-r for r in d])):
        if v>0:eq.add(eye[p])
    for i,t,_ in extras:eq.add(costs(i,t))
    if len(eq.basis)<s:
        # In a degenerate basis, unused actions can have zero reduced cost.
        def near(row):
            denom=max(map(abs,row))
            return abs(sum(float(x)*y for x,y in zip(row,numeric,strict=True)))/float(denom)
        candidates=eye+[v for i,r in enumerate(rows) for t in range(len(r))
                        if t!=anchor[i] and any(v:=costs(i,t))]
        for r in sorted(candidates,key=near):
            eq.add(r)
            if len(eq.basis)==s:break
    solution=eq.solution()
    if solution and min(solution)>=0:yield solution[:k],solution[k:]
    # An approximate nonnegative vector still gives a rigorous one-sided certificate.
    r=tuple(F(max(0.,v)) for v in numeric)
    if sum(r[k:])>0:yield r[:k],tuple(x/sum(r[k:]) for x in r[k:])


def solve(rows,observed):
    k,m=check_rows(rows)
    check=total_at(rows,observed)
    assert min(check[0],default=0)>=0
    anchor,extras=tuple(observed),()
    y,a=(F(),)*k,(F(1,m),)*m
    upper=max(check[1])
    lower=dual(rows,y,a)
    for prefer in (True,False):
        order=[sorted(range(len(row)),key=lambda j:(t!=j if prefer else t==j,j))
               for row,t in zip(rows,observed,strict=True)]
        try:lp=numerical(rows,order,prefer)
        except ArithmeticError:continue
        seen=set()
        for threshold in (1e-9,1e-13,1e-7,1e-5):
            for base,add in primal(rows,lp,threshold):
                if add in seen:continue
                seen.add(add)
                b,d=totals(rows,base,add)
                if max(d)<upper or (max(d)==upper and len(add)<len(extras)):
                    anchor,extras,upper=base,add,max(d)
                for prices,weights in prices_for(rows,base,add,lp[1]):
                    q=dual(rows,prices,weights)
                    if q>lower:y,a,lower=prices,weights,q
                    if lower==upper:break
                if lower==upper:break
            if lower==upper:break
        if not seen:
            for prices,weights in prices_for(rows,anchor,extras,lp[1]):
                q=dual(rows,prices,weights)
                if q>lower:y,a,lower=prices,weights,q
        assert lower<=upper
        if lower==upper:break
    audit=certify(rows,anchor,extras,y,a)
    return dict(anchor=list(anchor),extras=[[i,t,str(x)] for i,t,x in extras],
                y=list(map(str,y)),a=list(map(str,a)),audit=audit)


def read_witness(item):
    return (tuple(item['anchor']),tuple((i,t,F(x)) for i,t,x in item['extras']),
            tuple(map(F,item['y'])),tuple(map(F,item['a'])))


def verify(rows,item):
    params=read_witness(item)
    assert certify(rows,*params)==item['audit']
    return params
