"""Ordered interventions for a single, previously selected two-receipt example."""
from math import isfinite
from hashlib import sha256
import json

N=384
CAP=24
WIDTHS=(96,N)
SIZES=(481,769)
LAYOUTS=('singleton','nine')
ORIGINAL=(24,48,96,144,192,240,288,336,360)
PROMPT=1
RANK=157
BLOCK=174
EXTRA=('dense_design.py','dense_reader.py','dense_run.py')


def digest(obj):
    return sha256(json.dumps(obj,separators=(',',':'),sort_keys=True,
                             allow_nan=False).encode()).hexdigest()


def choices(k):
    """Return (predicted sites, predicted sum) in the frozen order."""
    assert k in WIDTHS
    b=(k//2,192)
    rows=[b]+[(b[0],s) for s in range(N+1) if s!=b[1]]
    rows+=[(r,b[1]) for r in range(1,k) if r!=b[0]]
    rows+=[(k*7//8,336),(k//8,48)]
    assert len(set(rows))==len(rows)==SIZES[WIDTHS.index(k)]
    seen=set(rows)
    assert all((k-r,N-s) in seen for r,s in rows)
    return rows


def packs(k,layout,smoke):
    rows=choices(k)
    b=rows[0]
    if smoke:
        # Cover repeated sites, the two zero endpoints, mirror pairs and an integer
        # action between the original fractions. The second pack uses all nine rows.
        a=[b,(b[0],0),(b[0],1),(b[0],217),(b[0],384),(1,192),(k-1,192),*rows[-2:]]
        c=[b]+[(r,192) for r in (1,k//8,k//4,3*k//8,5*k//8,3*k//4,7*k//8,k-1)]
        assert all(u in rows for u in a+c) and len(set(a))==len(set(c))==9
        if layout=='singleton':
            return [[z] for z in a+[(b[0],336),(k*7//8,192),b]]
        assert layout=='nine'
        return [a,c]
    if layout=='singleton':
        return [[z] for z in rows]
    assert layout=='nine'
    batches=[[b,*rows[j:j+8]] for j in range(1,len(rows),8)]
    assert all(len(v)==9 and len(set(v))==9 for v in batches)
    assert [b]+[u for v in batches for u in v[1:]]==rows
    return batches


def plan(smoke):
    return [dict(layout=name,k=k,batches=packs(k,name,smoke)) for name in LAYOUTS for k in WIDTHS]


def physical(k,slot,actions):
    """Deduplicate the support, preserving first occurrence. Padding is prefill only."""
    assert slot in (0,1) and k in WIDTHS and len(actions) in (1,9)
    if len(actions)==9:
        assert tuple(actions[0])==(k//2,192)
    assert len(set(map(tuple,actions)))==len(actions)
    counts=[]
    recipe=[]
    for r,s in actions:
        assert type(r) is type(s) is int and 0<r<k and 0<=s<=N
        n,m=(k-r,N-s) if slot else (r,s)
        if n not in counts:
            counts.append(n)
        recipe.append([counts.index(n),m,N-m])
    counted=len(counts)
    counts+=[k//2]*(len(actions)-counted)
    for (j,m,u),(r,s) in zip(recipe,actions,strict=True):
        assert (counts[j],k-counts[j])[slot]==r and (m,u)[slot]==s
    return counts,recipe,counted


def order(weights):
    assert len(weights)==2 and all(len(q)==N for q in weights)
    assert all(isfinite(t) and t>=0 for q in weights for t in q)
    return [sorted(range(i*N,i*N+N),key=lambda t:(-w[t%N],t)) for i,w in enumerate(weights)]


def masks(k,rank,first):
    assert k in WIDTHS and all(0<j<k for j in first)
    rows=[sorted(rank[0][:a]+rank[1][:k-a]) for a in first]
    assert all(len(set(q))==k for q in rows)
    return rows


def parents(smoke):
    return ('rksm3','skysm3',0) if smoke else ('rktrain3','skytrain3',BLOCK)


def selection(tasks,smoke):
    assert len(tasks)==(1 if smoke else 186)
    keys=[key for key,_ in tasks]
    assert len(set(keys))==len(keys)
    i=parents(smoke)[-1]
    rank=0 if smoke else RANK
    assert sorted(keys)[rank]==keys[i]
    assert smoke or rank*8+PROMPT==1257
    return i,tasks[i]


class Progress:
    """Private diagnostic copy. It is never a resumable job or a source of grades."""
    def __init__(self,out):
        self.where={}
        self.phase='setup'
        self.file=out.with_name(out.name+'.progress.jsonl').open('x',encoding='utf8')
    def __enter__(self):
        self.mark('setup')
        return self
    def mark(self,phase,**data):
        self.phase=phase
        event=dict(where=self.where,phase=phase,**data)
        self.file.write(json.dumps(event,separators=(',',':'),allow_nan=False)+'\n')
        self.file.flush()
    def begin(self,orient,group,index):
        self.where=dict(orientation=orient,layout=group['layout'],k=group['k'],batch=index)
        self.mark('begin',actions=group['batches'][index])
    def __exit__(self,kind,value,tb):
        try:
            if kind is not None:
                self.mark('failed',during=self.phase,error=kind.__name__)
            else:
                self.mark('done')
        finally:
            self.file.close()
