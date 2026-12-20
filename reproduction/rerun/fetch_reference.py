"""Audit the saved two-page choices from the raw scan before opening any new readings."""
from collections import Counter
import math
from . import document_scores as old
from .fetch import fetch_design as plan
from .score import item, read, digest
from window_design import digest as content


def rerank(scores):
    assert len(scores)>=2 and all(math.isfinite(x) for x in scores)
    # Python sorting is stable in descending order as well.
    top=sorted(range(len(scores)),key=scores.__getitem__,reverse=True)
    a,b=top[:2]
    return top, [min(a,b),max(a,b)], int(a>b)


def verify_choice(q,m):
    order,pair,side=rerank(q['original']['scores'])
    assert order==q['original']['rank'] and len(order)==m
    assert (order,pair,side)==plan.select(q['original']['scores'])
    return pair,side


def saliency(row):
    return [old.unpack(p['saliency'],768) for p in row['visual']]


def ranks(weights):
    return [sorted(range(768),key=s.__getitem__,reverse=True) for s in weights]


def direct(weights,w):
    """Independently construct every position and source by grid order with inverse ranks."""
    assert w in (0,1) and len(weights)==2
    a,b=ranks(weights)
    ordinal={p+j*768:i for j,t in enumerate([a,b]) for i,p in enumerate(t)}
    def keep(on,off):
        return [p for p in range(1536) if ordinal[p]<(on if p//768==w else off)]
    u=keep(192,192)
    v=keep(336,48)
    h=keep(384,0)
    donors=[p for p in u if w==p//768]
    # In each group of four consecutive pool entries use offsets 0, 2 and 3.
    select=[t for j,t in enumerate(donors) if j%4!=1]
    assert len(select)==144
    it=iter(select)
    shared=set(u)
    x=[p if p in shared else next(it) for p in v]
    assert next(it,None) is None and len(set(x))==240 and set(x)<=shared
    assert all(i//768==j//768 for i,j in zip(x,v,strict=True))
    return [u,v,v,h],[u,v,x,h]


def check_pair(sal,pair,w,ordered):
    expected=direct([sal[i] for i in pair],w)
    actual=plan.layouts([ordered[i] for i in pair],w)
    assert actual==expected
    return content(actual)


def recount(root,key):
    """Return a commitment to all page ranks, site orders, visible questions and index maps."""
    prev=old.generate(root,key)[1]
    dev=key=='lfsm3'
    ticks={k:Counter() for k in old.ORDER}
    displays=[]
    for i in range(prev['blocks']):
        path=item(root,key,i)
        r=read(path)
        m=len(r['pixels'])
        sal=saliency(r)
        ordered=ranks(sal)
        expected=[[j*768+t for t in sorted(row[:192])] for j,row in enumerate(ordered)]
        assert content(expected)==r['ids']
        probes=[]
        unique=set()
        stats=ticks[r['panel']]
        stats.update(displays=1,slots=m)
        for q in r['queries']:
            pair,side=verify_choice(q,m)
            unique.update(pair)
            scores=q['original']['scores']
            ordered_values=sorted(scores,reverse=True)
            stats.update(inputs=1,earlier=int(side==0),top=int(ordered_values[0]==ordered_values[1]),
                         cutoff=int(m>=3 and ordered_values[1]==ordered_values[2]),
                         same=int(r['pixels'][pair[0]][0]==r['pixels'][pair[1]][0]))
            if dev:assert (m,q['visible']['words'],side)==((19,33,1),(9,21,0))[i]
            probes.append([q['visible'],pair,side,check_pair(sal,pair,side,ordered)])
            if dev:check_pair(sal,pair,1-side,ordered)
        stats.update(selected=len(unique))
        displays.append(dict(parent=digest(path),ids=r['ids'],order=content(ordered),
                             selected=sorted(unique),probes=content(probes)))
    if not dev:
        for k,vals in zip(old.ORDER,((121,5562,475,228,0,2,0,767),(398,4284,1918,923,4,5,8,1615)),strict=True):
            assert [ticks[k][z] for z in ('displays','slots','inputs','earlier','top','cutoff','same','selected')]==list(vals),ticks[k]
    inventory=dict(spec=prev['spec'],counts=ticks,projection=content(displays),files=content([z['parent'] for z in displays]))
    return inventory,prev


def confirm_ids(z):
    """Independent action list in increasing winner mass. Indices refer to physical prefix rows."""
    u=[0,24,48,96,192,288,336,360,384]
    rows=[(0,j) for j in u]+[(2,j) for j in u]+[(1,192),(1,336),(3,384)]
    recipe=[[row,384-m,m] if z else [row,m,384-m] for row,m in rows]
    assert [list(t) for t in plan.branch(z)]==recipe
    return recipe
