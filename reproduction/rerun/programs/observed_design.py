"""Apply one observed quota, its neutralization, its reflection, and a two-order average."""
import math
RULES=('used','equal','reflect','sym')
TYPES=('direct','paired','salient')
NAMES=('O','C','RD','SD','M','B','RE','SE','VM','V','RV','SV')

def policy(tokens,weights,n):
    assert len(tokens)==2*n and len(weights)==2 and n%2==0 and n>=4
    assert all(isinstance(t,int) and t>=0 for t in tokens)
    assert all(len(w)==n and min(w)>=0 and all(map(math.isfinite,w)) for w in weights)
    order=sorted(range(2*n),key=lambda i:(-tokens[i],i))
    native=sorted(order[:n])
    d=sum(i<n for i in native)
    r=min(n-1,max(d,1))
    slots=[[i for i in order if i//n==j] for j in (0,1)]
    paired=sorted(slots[0][:n//2]+slots[1][:n//2])
    salient=sorted(i+n*j for j,w in enumerate(weights) for i in sorted(range(n),key=lambda p:(-w[p],p))[:n//2])
    direct=sorted(slots[0][:r]+slots[1][:n-r])
    if r==d:assert native==direct
    assert all(len(z)==n and len(set(z))==n for z in (direct,paired,salient))
    return dict(count=d,quota=r,original=native,masks=[direct,paired,salient])

def recipe(n,r,back):
    assert min(r,back)>0 and max(r,back)<n
    sym=(r+n-back)/2
    return [(p,a,n-a) for p in range(3) for a in (r,n//2,n-r,sym)]
