"""One unmodified, single-question decision per call. Units are post-merger visual keys."""
from math import isfinite
from mp_design import budget
from implicit_design import layout
COLD=('dense','equal','probe','hard','B','M','O','E')
CONTROL=('B','M','O','E')
COUNTS=dict(photo=16,cord=16,charts=24,mp=32)
REPEATS=2
def cycle(names,i,rep):
    assert rep in (0,1)
    j=i%len(names)
    y=names[j:]+names[:j]
    return y if not rep else y[::-1]
def dims(src,h,w,pages):
    n=h*w
    if src=='mp':
        assert n==768
        z=budget(pages)
        return dict(h=h,w=w,n=n,pages=pages,p=z['per'],k=z['reader'],total=z['total'])
    assert pages==2
    if src in ('photo','cord'):assert n==384
    z=layout(h,w)
    return dict(h=h,w=w,n=n,pages=2,p=z['p'],k=z['k'],total=n)
def orders(weight,d):
    n=d['n']
    assert len(weight)==d['pages'] and all(len(z)==n and all(map(isfinite,z)) for z in weight)
    return [sorted(range(j*n,(j+1)*n),key=lambda i:(-z[i%n],i)) for j,z in enumerate(weight)]
def need(mode,d):
    return mode in ('M','O','E','hard') or (mode=='B' and d['pages']>2)
def schedule(mode,d,rank,pick):
    k=d['k'];p=d['pages'];n=d['n']
    if mode=='equal':
        counts=[d['total']//p+int(j<d['total']%p) for j in range(p)]
        nominal=counts[:]
    else:
        assert mode in CONTROL+('hard',)
        if not pick:
            assert not need(mode,d) and p==2
            pick=[0,1]
        assert sorted(pick)==list(range(p))
        first,second=pick[:2]
        m=k//8
        z=k if mode in ('E','hard') else k-m if mode=='O' else k//2
        nominal_count=k-m if mode=='M' else z
        counts=[0]*p;counts[first]=z;counts[second]=k-z
        nominal=[0]*p;nominal[first]=nominal_count;nominal[second]=k-nominal_count
    ids=sorted(i for values,c in zip(rank,counts,strict=True) for i in values[:c])
    assert len(ids)==len(set(ids))==sum(nominal)==sum(counts)
    return ids,counts,nominal
def planned_caches(mode):
    assert mode in CONTROL
    return ((0,1),(1,0)) if mode in ('E','O') else ((0,1),)
def ideal(mode,d):
    if mode=='dense':return [d['n']*d['pages'],0]
    return [d['total'] if mode in ('probe','equal') else d['k'],d['p']*d['pages'] if need(mode,d) else 0]
