"""Allocate retained positions without reading a question, annotation or score."""
from native_pairs_design import masks
from spatial_priority import order
from math import isfinite

ORIENT=('ratio0','ratio1','one0','one1')
OLDROWS=(2,0,3,4)


def increments(n):
    assert type(n) is int and n>0
    low=192//n
    high=(192+n-1)//n
    return tuple(sorted({0,48,96,192,low,high}))


def names(n,extra=()):
    a=tuple(sorted(set(increments(n))|set(extra)))
    assert all(type(j) is int and 0<=j<=192 for j in a)
    return ORIENT+tuple('b'+str(384+2*j) for j in a)


def ranking(weights):
    if weights is None:
        positions=order(9,9,5)
        lists=[[p+405*s for p in positions] for s in range(2)]
    else:
        assert len(weights)==2
        lists=[]
        for side,w in enumerate(weights):
            assert len(w)==768 and all(isfinite(x) and x>=0 for x in w)
            lists.append([768*side+p for p in sorted(range(768),key=lambda j:(-w[j],j))])
    for side,z in enumerate(lists):
        k=len(z)
        assert k in (405,768) and sorted(z)==list(range(side*k,(side+1)*k))
    return lists


def design(n,weights,extra=()):
    ranked=ranking(weights)
    x,y=ranked
    original=masks(weights)
    table={}
    for key in names(n,extra):
        if key in ORIENT:
            a,b=(336,48) if key.startswith('ratio') else (384,0)
            if key.endswith('1'):a,b=b,a
        else:
            a=b=int(key[1:])//2
        z=sorted(x[:a]+y[:b])
        assert z==sorted(set(z)) and len(z)==a+b and sum(v<len(x) for v in z)==a
        assert set(z)<=set(original['equal'])
        table[key]=z
    for k,i in zip(ORIENT,OLDROWS,strict=True):assert table[k]==original['rows'][i]
    assert table['b384']==original['rows'][1] and table['b768']==original['equal']
    even=[v for k,v in table.items() if k.startswith('b')]
    assert all(set(p)<set(q) for p,q in zip(even,even[1:]))
    assert len(set(map(tuple,table.values())))==len(table)
    return table


def distinct(keys):
    """Keep the first physical call for each exact question digest within one gallery."""
    cache={}
    idx=[]
    for value in keys:
        assert type(value) is str and len(value)==64 and all(t in '0123456789abcdef' for t in value)
        idx.append(cache.setdefault(value,len(cache)))
    assert cache and sorted(set(idx))==list(range(len(cache)))
    return idx
