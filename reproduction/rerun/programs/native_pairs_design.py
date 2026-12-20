"""Select native two-page documents, unweighted by question count, before any scoring."""
from collections import defaultdict
from math import isfinite
from mp_design import group_rows,inventory,tag
from natural_design import axes
from spatial_priority import order

WIDTH=384
LEVELS=(48,192,336)
COUNTS=LEVELS+(384,0)
RULES=tuple((i//3,m,384-m) for i,(n,m) in enumerate(axes(WIDTH)))+(
        (3,384,0),(4,0,384),(1,384,0),(1,0,384))
ANCHORS=(0,4,8,9,10)
assert tuple(COUNTS[i] for i in range(5))==tuple(RULES[t][1] for t in ANCHORS)

def grouped(rows,smoke=False):
    past=inventory(rows)
    assert len(rows)==5187 and len(past)==396
    if smoke:
        # Intentionally use previously seen development pages, never new study components.
        x=min(past[:32],key=lambda e:e['row']['n']);r=x['row']
        return [dict(key=x['key'],galleries=[dict(pages=r['pages'][:2],items=[r])])]
    old={c['key'] for c in past}
    result=[]
    for values in group_rows(rows).values():
        h=tag('component',*sorted(v['qid'] for v in values))
        if h in old:continue
        bins=defaultdict(list)
        for v in values:
            if v['n']==2 and v['qlen']>0 and any(t.strip() for t in v['labels']):
                bins[tuple(v['pages'])].append(v)
        if not bins:continue
        groups=[dict(pages=list(k),items=sorted(v,key=lambda r:tag('question',r['qid'])))
                for k,v in sorted(bins.items(),key=lambda z:tag('sequence',*z[0]))]
        result.append(dict(key=h,galleries=groups))
    assert len(result)==len(set(x['key'] for x in result))==173
    pages=[g for c in result for g in c['galleries']]
    assert len(pages)==len(set(tuple(z['pages']) for z in pages))==184
    assert sum(len(g['items']) for g in pages)==834
    return sorted(result,key=lambda c:tag('order',c['key']))

def selection(rows,smoke,offset,limit):
    assert min(offset,limit)>=0
    if smoke:assert limit==1 and offset==0
    choices=grouped(rows,smoke)[offset:]
    return choices[:limit] if limit else choices

def subset(blocks):
    return [r for c in blocks for g in c['galleries'] for r in g['items']]

def masks(weights=None):
    if weights is None:
        n=405
        local=order(9,9,5)
        ranks=[[n*j+i for i in local] for j in (0,1)]
    else:
        n=768
        assert len(weights)==2 and all(len(row)==n and all(isfinite(v) and v>=0 for v in row) for row in weights)
        ranks=[sorted(range(j*n,(j+1)*n),key=lambda i:(-vals[i%n],i)) for j,vals in enumerate(weights)]
    both=[sorted(ranks[0][:k]+ranks[1][:384-k]) for k in COUNTS]
    single=[sorted(v[:192]) for v in ranks]
    equal=sorted(ranks[0][:384]+ranks[1][:384])
    assert both[1]==sorted(single[0]+single[1])
    assert len(set(equal))==768 and all(len(ids)==len(set(ids))==384 and set(ids)<=set(equal) for ids in both)
    assert [len(set(both[1])|set(m)) for m in both]==[528,384,528,576,576]
    return dict(rows=both,preview=single,equal=equal)

def orientation(first):
    assert first in (0,1)
    # n,m relative to the selected page, independently of its original position.
    def index(j,k):
        return 3*(2-j if first else j)+(2-k if first else k)
    return dict(B=index(1,1),M=index(1,2),C=index(2,1),O=index(2,2),X=index(0,2),Y=index(2,0),
                A=index(0,0),L=index(0,1),R=index(1,0),E=9+first,H=11+first,Eopp=10-first,Hopp=12-first)

