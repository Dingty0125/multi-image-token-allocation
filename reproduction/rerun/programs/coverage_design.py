"""Full or core physical width, two totals, five allocations with complementary display directions."""
import math
FRAC=(-2,-1,0,1,2)
def table(n,k):
    assert k%2==n%2==0 and 0<k<2*n and k//8>0
    a=k//8
    return tuple((total,j) for total in (k,2*n) for j in FRAC)
def targets(j,k):
    a=k//8
    assert j in FRAC
    return (0,a,k//2,k-a,k)[2+j]
def scale(n,k,count,total,j):
    # Integer physical count per image. Fractions are relative to k, even at the large total.
    assert 2*count in (k,n*2)
    p=targets(j,k)
    return tuple(math.log((total*t)/(k*count)) if t else -math.inf for t in (p,k-p))
def idx(total,frac,side,n,k):
    assert side in (0,1)
    return table(n,k).index((total,frac*(1-2*side)))
