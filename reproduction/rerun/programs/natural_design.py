"""Pair-specific integer grid. Orders are by physical image, never by the annotations."""
from itertools import product
from mass_design import design
def levels(k):
    assert 0<k and k%2==0 and k//8>0
    return (k//8,k//2,k-k//8)
def axes(k):return tuple(product(levels(k),repeat=2))
def masks(k,weights):
    n=len(weights[0])
    ranks=[sorted(range(n*i,n*i+n),key=lambda x:(-w[x%n],x)) for i,w in enumerate(weights)]
    return design(ranks,k,levels(k))
def document(k,w,pg,n):
    assert len(w)%n==0 and 0<=pg[0]<pg[1]<len(w)//n
    orders=[sorted(range(i*n,i*n+n),key=lambda x:(-w[x],x)) for i in pg]
    return design(orders,k,levels(k))
