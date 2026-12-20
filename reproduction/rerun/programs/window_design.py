"""Identify fixed document groups and read allocations using no answer or evidence labels."""
from collections import Counter,defaultdict
from hashlib import sha256
from math import isfinite
import json
from mp_design import group_rows,tag
from spatial_priority import order
from balanced_design import distinct

KEYS=('doc','file','index','n','page_ids','pages','qid','qlen','qsha')
COUNT={1:10,2:11,3:12,4:15,5:11,6:6,7:6,8:3,9:3,10:1,11:2}
READERS={'3':'3b','7':'7b','s':'smol2'}
BLOCKS={'double':173,'triple':80,'window':119}
ROUTE={'double':'aod','triple':'aot','window':'aow'}
READ={'triple':'art','window':'arw'}


def project(r):
    return {k:r[k] for k in KEYS}


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def identity(x):
    return tag('component',*sorted(q['qid'] for q in x))


def ordered(items):
    return sorted(items,key=lambda x:tag('question',x['qid']))


def displays(group,number):
    bins=defaultdict(list)
    for r in group:
        if r['n']==number:bins[tuple(r['pages'])].append(r)
    return [dict(pages=list(p),items=ordered(bins[p])) for p in sorted(bins,key=lambda x:tag('sequence',*x))]


def distinct_requests(g):
    return distinct([r['qsha'] for r in g['items']])


def distinct_count(g):
    return len(set(distinct_requests(g)))


def cohort(rows):
    minimal=[project(r) for r in rows]
    assert len(minimal)==len(set(r['qid'] for r in minimal))==5187
    assert all(1<=r['n']<=20 and r['qlen']>0 for r in minimal)
    bins=group_rows(minimal)
    old=[];pairs=[];tri=[];one=[]
    for group in bins.values():
        key=identity(group)
        earlier=[r for r in group if 4<=r['n']<=20]
        if earlier:
            old.append(dict(key=key,row=ordered(earlier)[0]))
        elif two:=displays(group,2):
            pairs.append(dict(key=key,galleries=two))
        elif three:=displays(group,3):
            assert len(three)==1
            tri.append(dict(key=key,galleries=three))
        else:
            assert all(r['n']==1 for r in group)
            one.append((key,group))
    assert (len(old),len(pairs),len(tri),len(one))==(396,173,80,278)
    assert len(set(x['key'] for x in old+pairs+tri)|{k for k,_ in one})==len(bins)==927
    for table in (old,pairs,tri):table.sort(key=lambda t:tag('order',t['key']))
    donors=[v['row'] for v in old[:32]]
    assert len({t['qsha'] for t in donors})==32
    pool=[]
    for key,items in one:
        if len({tuple(x['pages']) for x in items})!=1:continue
        candidates=sorted(items,key=lambda r:tag('window-question',r['qid']))
        ids=list(dict.fromkeys(q['qsha'] for q in candidates))[:2]
        if len(ids)<2:continue
        selected=[x for u in ids for x in candidates if x['qsha']==u]
        assert len({r['qsha'] for r in selected})==2
        pool.append((key,selected))
    pool.sort(key=lambda x:tag('window-order',x[0]))
    assert len(pool)==238
    windows=[]
    for i in range(0,len(pool),2):
        (u,left),(v,right)=pool[i:i+2]
        available=[left[0]['pages'][0],right[0]['pages'][0]]
        assert len(set(available))==2
        items=left+right
        assert len(set(q['qsha'] for q in items))==4
        windows.append(dict(key=tag('window',u,v),galleries=[
            dict(pages=available,items=items),dict(pages=available[::-1],items=items)]))
    assert len(windows)==119
    tables=dict(window=windows,triple=tri,double=pairs)
    qsets={};past=set()
    for name,groups in tables.items():
        all_g=[g for v in groups for g in v['galleries']]
        all_q=[x for g in all_g for x in g['items']]
        qsets[name]={r['qsha'] for r in all_q}
        page_bytes=set(p for x in all_q for p in x['pages'])
        assert not page_bytes&past
        past.update(page_bytes)
        n=list(map(distinct_count,all_g))
        stats=(len(all_g),len(all_q),sum(n),sum(x>1 for x in n),sum(x for x in n if x>1))
        assert stats==dict(window=(238,952,952,238,952),triple=(80,346,344,70,334),
                           double=(184,834,831,166,813))[name]
        if name=='triple':assert len(page_bytes)==240 and Counter(n)==COUNT
    assert not past.intersection(p for t in donors for p in t['pages'])
    assert not any(t['qsha'] in qsets['double'] for t in donors)
    hit,=[i for i,t in enumerate(donors) if t['qsha'] in qsets['triple']]
    # Use exactly the earlier one-item development pages for two-page compatibility.
    dev=min(old[:32],key=lambda v:v['row']['n'])
    return tables,donors,hit,dev


def schedule(rows,panel,smoke):
    block,donors,hit,dev=cohort(rows)
    if smoke:
        p=dev['row']['pages'][:3 if panel=='triple' else 2]
        raw=dict(pages=p,items=[dev['row']])
        g=[raw] if panel!='window' else [raw,dict(pages=p[::-1],items=raw['items'])]
        groups=[dict(key=dev['key'],galleries=g)]
    else:
        groups=block[panel]
    if panel=='window':
        donors=[];hit=None
    return groups,donors,hit


def assignments(n):
    b,r=divmod(128,n)
    return (b+1,)*r+(b,)*(n-r)


def widths(panel,n,smoke=False):
    if panel=='window':return (384,576,768)
    assert panel=='triple' and n in COUNT
    spread={j for k in (COUNT if smoke else [n]) for j in assignments(k)}
    return tuple(sorted({384,480,576,768}|{384+3*t for t in spread}))


def ordered_actions(panel,n,smoke):
    m=3 if panel=='triple' else 2
    sizes={name+str(i):[f if j==i else (384-f)//(m-1) for j in range(m)]
           for name,f in [('ratio',336),('one',384)] for i in range(m)}
    for k in widths(panel,n,smoke):
        assert k%m==0
        sizes['b'+str(k)]=[k//m]*m
    return sizes


def rank(weights,m):
    if weights is None:
        t=order(9,9,5)
        return [[i+405*j for i in t] for j in range(m)]
    assert len(weights)==m
    out=[]
    for j,w in enumerate(weights):
        assert len(w)==768 and all(isfinite(i) and i>=0 for i in w)
        out.append([v+768*j for v in sorted(range(768),key=lambda i:(-w[i],i))])
    return out


def plans(panel,n,smoke,weights):
    m=3 if panel=='triple' else 2
    orders=rank(weights,m)
    cells=len(orders[0])
    masks={}
    for k,limits in ordered_actions(panel,n,smoke).items():
        ids=sorted(j for v,t in zip(orders,limits,strict=True) for j in v[:t])
        assert len(set(ids))==len(ids)==sum(limits)
        assert [sum(j//cells==side for j in ids) for side in range(m)]==limits
        masks[k]=ids
    masks['dense']=list(range(m*cells))
    assert len({tuple(i) for i in masks.values()})==len(masks)
    if panel=='triple':
        assert sum(len(masks['b'+str(384+3*t)]) for t in assignments(n))==384*(n+1)
    else:assert len(masks)==8
    return masks


def selector(weights):
    m=len(weights)
    assert m in (2,3)
    ranks=rank(weights,m)
    result={term:[sorted(q[:width//m]) for q in ranks] for term,width in [('large',384),('small',192)]}
    assert all(set(a)<set(b) for a,b in zip(result['small'],result['large'],strict=True))
    return result


def ancestry(panel,smoke,reader,select):
    tag='sm' if smoke else 'eval'
    assert panel in BLOCKS and reader in READERS
    if select:
        assert reader=='3'
        source='pw'+tag+'3' if panel=='double' else 'mpdev3'
        code=ROUTE[panel]
    else:
        assert panel in READ
        source=ROUTE[panel]+tag+'3'
        code=READ[panel]
    deps=[source,'mpdev3','mppsm'+reader]
    if panel=='double':deps.append('mpp'+tag+'3')
    return code+tag+reader,tuple(dict.fromkeys(deps))


def size(panel,smoke,groups,select):
    rows=[g for t in groups for g in t['galleries']]
    n=sum(map(distinct_count,rows))
    external=0 if panel=='window' else 32*len(rows)
    queries=n*(1 if panel=='double' else 2)
    answers=0 if select else sum((1+len(ordered_actions(panel,distinct_count(g),smoke)))*distinct_count(g) for g in rows)
    if not smoke and not select:assert answers=={'window':7616,'triple':4264}[panel]
    return dict(blocks=len(groups),galleries=len(rows),questions=sum(len(g['items']) for g in rows),unique=n,
                external=external if select else 0,previews=queries if select else 0,answers=answers)
