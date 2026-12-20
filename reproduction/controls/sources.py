"""Exact consequences of ordinary prefix observations at a fixed total.

Only for a scalar model with known positive exponentiated logits, common
scale, known nonvisual terms and invariant keys, queries and values.
"""
from fractions import Fraction as F
from itertools import accumulate


def feasible(lower,upper,budget):
    lo,hi=map(tuple,(lower,upper))
    if len(lo)!=len(hi) or not lo or any(type(i) is not int for i in lo+hi+(budget,)):
        raise ValueError('integer bounds and one positive integer total required')
    if any(a<0 or b<a for a,b in zip(lo,hi)) or not (0<budget and sum(lo)<=budget<=sum(hi)):
        raise ValueError('infeasible bounds')
    l=tuple(max(a,budget-sum(hi)+b) for a,b in zip(lo,hi))
    u=tuple(min(b,budget-sum(lo)+a) for a,b in zip(lo,hi))
    return l,u


class Grid:
    """Ordinary sweep with a connected graph of interchangeable positions."""
    def __init__(self,lower,upper,budget):
        self.lo,self.hi=feasible(lower,upper,budget)
        self.size=len(self.lo)
        self.k=budget
        self.nvars=tuple(b-a for a,b in zip(self.lo,self.hi))
        moving=sum(v>0 for v in self.nvars)
        if not (moving>=3 or moving==2 and self.k-sum(self.lo)==1):
            raise ValueError('need a connected nonempty exchange graph')
        self.rank=sum(self.nvars)
        self.fixed=sum(self.lo)

    def coefficients(self,allocation,weights,denominator=1):
        """Coefficient of each free group offset for one reweighted head output."""
        x,w=tuple(allocation),tuple(map(F,weights))
        if len(x)!=self.size or sum(x)!=self.k or len(w)!=self.size:
            raise ValueError('wrong count or dimension')
        if not all(type(t) is int and a<=t<=b for a,b,t in zip(self.lo,self.hi,x)):
            raise ValueError('allocation lies outside of the observed sweep')
        if min(w)<0 or denominator<=0:
            raise ValueError('invalid multiplier or denominator')
        total=sum(t*v for t,v in zip(x,w))
        return tuple((v-total/self.k)/F(denominator) if a else F(0) for v,a in zip(w,self.lo))

    def perturb(self,offsets):
        """Realize a requested vector of free group offsets in numerator coordinates."""
        g=tuple(map(F,offsets))
        if len(g)!=self.size or any(v and not a for v,a in zip(g,self.lo)):
            raise ValueError('only sources with positive compulsory counts have an offset')
        delta=-sum(g)/self.k
        # Spread the free contribution uniformly across the compulsory entries.
        return tuple(((delta+v/l,)*l if l else ())+(delta,)*(u-l)
                     for v,l,u in zip(g,self.lo,self.hi))


def design(s,k):
    """SK ordinary count vectors. The lower bounds must be zero and each capacity at least K."""
    if type(s) is not int or type(k) is not int or s<3 or k<1:
        raise ValueError('need S >= 3, K >= 1')
    zeros=(0,)*(s-3)
    rows=[(i,k-i,0)+zeros for i in range(k+1)]
    rows.extend((i-1,k-i,1)+zeros for i in range(1,k+1))
    rows.extend((k-j,0,j)+zeros for j in range(2,k+1))
    for r in range(3,s):
        for j in range(1,k+1):
            rows.append((k-j,)+(0,)*(r-1)+(j,)+(0,)*(s-r-1))
    assert len(rows)==len(set(rows))==s*k and all(sum(x)==k for x in rows)
    return tuple(rows)


def recover(s,k,measurements):
    """Invert the design from corrected numerators (output times denominator minus extra sum)."""
    rows=design(s,k)
    if set(measurements)!=set(rows):
        raise ValueError('supply every design row exactly once')
    vals=[F(measurements[r]) for r in rows]
    ordinary=vals[:k+1]
    reduced=vals[k+1:2*k+1]
    diff=[a-b for a,b in zip(ordinary[1:],reduced)]
    c1=(ordinary[k]-sum(diff))/k
    a=[v+c1 for v in diff]
    u=list(accumulate(a,initial=F(0)))
    v=[ordinary[k-j]-u[k-j] for j in range(k+1)]
    def invert(z):
        return tuple(y-x for x,y in zip(z,z[1:]))
    out=[tuple(a),invert(v)]
    for g in range(2,s):
        sums=[F(0)]
        for j in range(1,k+1):
            idx=(k-j,)+(0,)*(g-1)+(j,)+(0,)*(s-g-1)
            sums.append(F(measurements[idx])-u[k-j])
        out.append(invert(sums))
    return tuple(out)


def few_triples(s,k):
    """Another SK-row design, using the minimum number of three-source allocations."""
    if type(s) is not int or type(k) is not int or s<3 or k<1:
        raise ValueError('need S >= 3, K >= 1')
    h,m=k//2,(k-1)//2
    zeros=(0,)*(s-3)
    ab=[(j,k-j,0)+zeros for j in range(k+1)]
    ac=[(j,0,k-j)+zeros for j in range(k)]
    bc=[(0,j,k-j)+zeros for j in range(1,h+1)]
    triples=[(1,j,k-1-j)+zeros for j in range(1,m+1)]
    extra=[(k-j,)+(0,)*(r-1)+(j,)+(0,)*(s-r-1)
           for r in range(3,s) for j in range(1,k+1)]
    rows=tuple(ab+ac+bc+triples+extra)
    assert len(rows)==len(set(rows))==s*k
    assert sum(sum(v>0 for v in row)>=3 for row in rows)==m
    return rows


def recover_few(s,k,measurements):
    """Recover weighted values from the minimal mixed-source design in O(SK) arithmetic."""
    rows=few_triples(s,k)
    if set(measurements)!=set(rows):
        raise ValueError('supply every design row exactly once')
    if k==1:
        return recover(s,k,measurements)
    h,m=k//2,(k-1)//2
    def y(a,b,c):
        return F(measurements[(a,b,c)+(0,)*(s-3)])
    u=[y(i,k-i,0) for i in range(k+1)]
    v=[y(i,0,k-i) for i in range(k+1)]
    w=[y(0,i,k-i) for i in range(1,h+1)]
    # L[j] is the sum of A's cumulative contributions at j and K-j.
    L=[u[k]]+[u[k-i]+v[i]-w[i-1] for i in range(1,h+1)]
    # A[j] = j*A[1] + remainder[j]. Use the measured triples to telescope.
    remainder=[F(0),F(0)]
    for i in range(1,m+1):
        t=y(1,i,k-1-i)
        remainder.append(remainder[-1]+w[i-1]+v[i+1]-v[i]-t)
    first=(L[h]-remainder[h]-remainder[k-h])/k
    a=[None]*(k+1)
    for i in range(h+1):
        a[i]=i*first+remainder[i]
        a[k-i]=L[i]-a[i]
    assert a[0]==0 and a[k]==u[k]
    def invert(z):
        return tuple(y-x for x,y in zip(z,z[1:]))
    result=[invert(a)]
    for r in range(1,s):
        seq=[F(0)]
        for j in range(1,k+1):
            row=(k-j,)+(0,)*(r-1)+(j,)+(0,)*(s-r-1)
            seq.append(F(measurements[row])-a[k-j])
        result.append(invert(seq))
    return tuple(result)
