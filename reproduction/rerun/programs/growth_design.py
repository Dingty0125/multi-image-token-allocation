"""Two physical count ladders, two nominal allocations, and independently expanded sources."""
from math import isfinite

N=384
CAP=24
LEVELS=('LL','HL','LH','HH')
READS=('B','M','C','O')
WIDTHS=(96,132,240,348,384)


def setting(cell,level,d):
    assert cell in READS and level in LEVELS and d in (0,1)
    count=[48,48] if cell in 'BM' else [84,12]
    sums=[192,192] if cell in 'BC' else [336,48]
    physical=[a*(4 if flag=='H' else 1) for a,flag in zip(count,level,strict=True)]
    return physical[::1-2*d],sums[::1-2*d]


def recipe(k):
    assert k in WIDTHS
    layouts=[]
    acts=[]
    lookup={}
    for stage in LEVELS:
        for d in range(2):
            for arm in READS:
                (left,right),sums=setting(arm,stage,d)
                if left+right!=k:continue
                if left not in layouts:layouts.append(left)
                cmd=[layouts.index(left),*sums]
                if cmd not in acts:acts.append(cmd)
                lookup[f'{stage}.{d}.{arm}']=acts.index(cmd)
    assert all(0<v<k and max(v,k-v)<=N for v in layouts)
    assert len(acts)=={96:7,132:4,240:6,348:4,384:7}[k]
    anchors=[]
    if k==384:
        anchors=[acts.index([i,v,k-v]) for i,v in enumerate(layouts)]
        assert layouts==[192,336,48] and anchors==[0,3,6]
    return dict(k=k,first=layouts,actions=acts,lookup=lookup,anchors=anchors)


def designs():
    config=[recipe(k) for k in WIDTHS]
    assert sum(len(z['actions']) for z in config)==28
    assert sum(len(z['lookup']) for z in config)==32
    return config


def masks(weights,k):
    assert len(weights)==2
    orders=[]
    for side,w in enumerate(weights):
        assert len(w)==N and all(isfinite(v) and v>=0 for v in w)
        orders.append([N*side+i for i in sorted(range(N),key=lambda r:(-w[r],r))])
    return [sorted(orders[0][:left]+orders[1][:k-left]) for left in recipe(k)['first']]


def access_plan(weights):
    high=masks(weights,384)
    partial=masks(weights,348)
    cfg=recipe(384)
    out=[]
    for d in (0,1):
        j=1+d
        short,full=partial[d],high[j]
        assert set(short)<set(full) and len(full)==384 and len(short)==348
        assert all(v//N!=d for v in set(full)-set(short))
        for arm in ('C','O'):
            idx=cfg['lookup'][f'HH.{d}.{arm}']
            act=cfg['actions'][idx]
            assert act[0]==j
            for name,active in [('A',short),('open',full)]:
                out.append(dict(action=act,ids=active,name=f'{name}.{d}.{arm}',original=idx))
    return out
