"""Compare the *same* pair of sources across a display swap at a half budget.

The input arrays contain the global priority scores in display order. The
output is independent of any expected answer or designated source. Use the
actual unmodified top-N set even if the reader later applies a one-site floor.
"""
from math import isfinite

def limits(n,a,b,m,t):
    """Sharp bounds on the number replaced at common within-source depth t.

    The two observed prefix sets have sizes a <= b and intersection m.
    """
    if not all(type(x) is int for x in (n,a,b,m,t)):
        raise TypeError('integer cardinalities required')
    if not (0<=m<=a<=b<=n and a+b-m<=n and 0<=t<=n):
        raise ValueError('infeasible sets or quota')
    if t<=a:
        return max(0,t-m),min(t,a+b-m-t)
    if t<=b:
        return a-m,min(t,b-m,n-t)
    return max(0,a+b-m-t),min(n-t,t-m)

def compare(original,reversed_order):
    if len(original)!=len(reversed_order) or not len(original) or len(original)%4:
        raise ValueError('need the same even number of locations per image')
    n=len(original)//2
    def order(values,flip):
        if not all(isfinite(x) and x>=0 for x in values):
            raise ValueError('invalid priority')
        # Sort stably before undoing the image swap. Local indices do not move.
        ids=sorted(range(2*n),key=values.__getitem__,reverse=True)
        return [(i+n*flip)%(2*n) for i in ids]
    u,v=order(original,0),order(reversed_order,1)
    records=[]
    for j in (0,1):
        x=[i for i in u if i//n==j]
        y=[i for i in v if i//n==j]
        r=sum(i//n==j for i in u[:n])
        s=sum(i//n==j for i in v[:n])
        def overlap(a,b):
            return len(set(x[:a])&set(y[:b]))
        records.append([r,s,overlap(r,s),overlap(r,r),overlap(s,s),overlap(n//2,n//2)])
    result=metrics(n,records)
    if result['D']!=len(set(u[:n])-set(v[:n])):
        raise ArithmeticError('incorrect alignment')
    return records

def metrics(n,records):
    """Compute distances from the sufficient intersection counts alone."""
    if type(n) is not int or n<=0 or n%2 or len(records)!=2:
        raise ValueError('expected two even grids and half retention')
    if any(sum(v[k] for v in records)!=n for k in (0,1)):
        raise ValueError('unequal budgets')
    d=n
    forced=extra=ra=rb=balanced=lo=hi=upper=0
    for r,s,m,mr,ms,mh in records:
        if not all(type(x) is int for x in (r,s,m,mr,ms,mh)):
            raise TypeError('integer counts only')
        a,b=sorted((r,s))
        d-=m
        forced+=abs(r-s)
        extra+=a-m
        for depth,overlap in ((r,mr),(s,ms),(n//2,mh)):
            left,right=limits(n,a,b,m,depth)
            if not left<=depth-overlap<=right:
                raise ValueError('the transported ranking is incompatible with the endpoints')
        ra+=r-mr
        rb+=s-ms
        balanced+=n//2-mh
        left,right=limits(n,a,b,m,n//2)
        lo+=left
        hi+=right
        upper+=sum(limits(n,a,b,m,t)[1] for t in (a,b))/2
    forced//=2
    rank=(ra+rb)/2
    assert d==forced+extra and extra<=rank<=upper<=extra+2*forced
    assert lo<=balanced<=hi
    second=1-(records[0][0]+records[1][1])/n
    return dict(K=n,D=d,F=forced,E=extra,RA=ra,RB=rb,R=rank,maxR=upper,gap=rank-extra,
                low=lo,high=hi,equal=balanced,nested=int(extra==0),changed=int(d>0),
                ranking=(rank+extra)/2,quantity=d-(rank+extra)/2,
                to_second=second,prefers_second=int(second>0))

def by_slot(records):
    """Return how many of the retained positions are in the first slot on each display."""
    return records[0][0],records[1][1]
