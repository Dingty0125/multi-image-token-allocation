"""Isometric coverage masks. Site indices use the unchanged 24 by 16 causal grid."""
from functools import lru_cache
from spatial_priority import order
from fraction_design import schedule

TAGS=('G','H','V','X')
WIDTHS=(96,384)
SIZES=(12,48,84,96,192,336)


def reflected(j,tag):
    assert 0<=j<384 and tag in TAGS
    r,c=divmod(j,16)
    if tag in ('V','X'):r=23-r
    if tag in ('H','X'):c=15-c
    return 16*r+c


@lru_cache(None)
def traversal(tag):
    ranked=tuple(reflected(j,tag) for j in order(24,16,1))
    assert sorted(ranked)==list(range(384))
    return ranked


def design():
    out=[]
    for k in WIDTHS:
        masks=[]
        f=schedule(384,k)
        assert f['sizes']==[k//2,7*k//8,k//8]
        for tag in TAGS:
            ranks=traversal(tag)
            for n in f['sizes']:
                m=sorted(ranks[:n])+sorted(384+i for i in ranks[:k-n])
                assert m==sorted(set(m)) and len(m)==k and sum(i<384 for i in m)==n
                masks.append(m)
        assert len(set(map(tuple,masks)))==len(masks)==12
        if out:
            for i,j in zip(out[0]['images'],masks,strict=True):assert set(i)<set(j)
        out.append(dict(k=k,images=masks,schedule=f))
    return out
