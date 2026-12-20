"""Nested spatial coverage of the two 384-site Qwen grids or the two five-tile grids."""
from spatial_priority import order
from fraction_design import schedule

RATES=('f1','n1','n4')
ARMS=('B','M0','M1','C0','C1','O0','O1')
EXTRAS=('full','one0','one1')
CAP=24
WIDTHS=(96,384)


def grid(dataset,smol):
    assert dataset in ('cord','photo')
    return (9,9,5) if smol else ((24,16,1) if dataset=='cord' else (16,24,1))


def masks(dataset,smol):
    dims=grid(dataset,smol)
    ranks=order(*dims)
    n=len(ranks)
    assert n==(405 if smol else 384)
    result=[]
    for k in WIDTHS:
        s=schedule(384,k)
        ids=[sorted(ranks[:j])+sorted(n+v for v in ranks[:k-j]) for j in s['sizes']]
        if result:assert all(set(x)<set(y) for x,y in zip(result[0]['ids'],ids,strict=True))
        assert all(len(set(x))==k for x in ids)
        result.append(dict(k=k,ids=ids,schedule=s))
    return dict(grid=list(dims),n=n,levels=result,one=[sorted(n*d+x for x in ranks[:384]) for d in (0,1)])


def positions():
    lookup={}
    for tag in RATES:
        k=384 if tag=='n4' else 96
        vals=schedule(384,k)['lookup']['fixed' if tag=='f1' else 'native']
        for arm in ARMS:
            entry=vals[int(arm[-1]) if arm!='B' else 0][arm[0]]
            lookup[tag+'.'+arm]=(int(k==384),entry)
    assert len(lookup)==len(set(lookup.values()))==21
    return lookup
