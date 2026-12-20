"""Two physical counts and two nominal measures. No answer, model or requested image here."""
from itertools import product
from math import log

SIZE=288
LEVELS=(36,144,252)
AXES=tuple(product(LEVELS,repeat=2))
ACTIVE=('text','all')
ZERO=(0,4,8)
REF=(1,4,7)
def scale(n,m,k=SIZE):
    assert 0<n<k and 0<m<k
    return log(m/n),log((k-m)/(k-n))
def design(rank,k=SIZE,levels=LEVELS):
    assert len(rank)==2 and 0<min(levels)<=max(levels)<k<=len(rank[0])==len(rank[1])
    assert len(set(rank[0]+rank[1]))==2*len(rank[0])
    return [sorted(rank[0][:n]+rank[1][:k-n]) for n,m in product(levels,repeat=2)]
def things(weights):
    rank=[sorted(range(j*384,j*384+384),key=lambda t:(-w[t%384],t)) for j,w in enumerate(weights)]
    return design(rank)

