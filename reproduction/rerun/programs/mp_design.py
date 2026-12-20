"""Outcome-independent MP-DocVQA cohort, masks and scores. All indices zero-based."""
from collections import defaultdict
from hashlib import sha256
from math import isfinite
H,W=32,24
R=H*W
PROMPT='Write one question that can be answered by reading this document page. Output only the question.'
def cue(question):
    return question.strip()+'\nAnswer the question using a single word or phrase.'
def supported(question):
    return 'Question: '+question.strip()+'\nCan the question be answered from this document page? Reply Yes or No.'
def tag(*args):
    return sha256('|'.join(map(str,(261216,'native_doc')+args)).encode()).hexdigest()

def group_rows(rows):
    parent={}
    def leader(k):
        parent.setdefault(k,k)
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    def merge(a,b):
        x=leader(a);y=leader(b)
        if x!=y:parent[max(x,y)]=min(x,y)
    for x in rows:
        key='d'+x['doc']
        for y in x['page_ids']:merge(key,'i'+y)
        for y in x['pages']:merge(key,'p'+y)
    bins=defaultdict(list)
    for x in rows:bins[leader('d'+x['doc'])].append(x)
    return bins

def inventory(rows):
    sets=group_rows(rows)
    seen=set();choices=[]
    for k,v in sets.items():
        candidates=[x for x in v if 4<=x['n']<=20 and x['qlen']>0 and any(s.strip() for s in x['labels'])]
        if not candidates:continue
        pick=min(candidates,key=lambda x:tag('question',x['qid']))
        group=tag('component',*sorted(x['qid'] for x in v))
        assert group not in seen
        seen.add(group)
        choices.append(dict(key=group,row=pick,size=len(v),eligible=len(candidates)))
    choices.sort(key=lambda x:tag('order',x['key']))
    return choices

def tasks(rows,split,offset=0,limit=0):
    assert split in ('dev','eval','smoke')
    chosen=inventory(rows)
    dev=chosen[:32]
    if split=='smoke':
        a=max(dev,key=lambda x:x['row']['n'])
        b=min((x for x in dev if x!=a),key=lambda x:x['row']['n'])
        sel=[a,b]
    elif split=='dev':sel=dev
    else:sel=chosen[32:]
    return sel[offset:offset+limit] if limit else sel[offset:]

def lev(a,b):
    if len(a)<len(b):a,b=b,a
    t=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        tmp=[i]
        for j,y in enumerate(b,1):tmp.append(min(t[j]+1,tmp[-1]+1,t[j-1]+(x!=y)))
        t=tmp
    return t[-1]

def grade(s,targets):
    pred=s.lower().strip()
    keys=[x.lower().strip() for x in targets]
    assert keys
    raw=0.0;correct=0
    if pred and pred!='none':
        correct=int(pred in keys)
        raw=max(1-lev(k,pred)/max(len(k),len(pred)) for k in keys)
    return dict(anls=raw if raw>=.5 else 0.,strict_anls=raw if raw>.5 else 0.,correct=correct,raw=raw)

def budget(n):
    assert 4<=n<=20
    return dict(per=384//n,reader=384,per_page_cap=192,total=(384//n)*n+384)

def grid_order():
    # Disperse via successive checkerboard/quadtree residues, including the bottom and right margins.
    def key(x):
        a,b=divmod(x,W)
        return tuple(v for j in range(5) for v in (((a>>j)+(b>>j))%2,(a>>j)%2))
    return sorted(range(R),key=key)

def table(w,n):
    assert len(w)==R*n and all(isfinite(x) and x>=0 for x in w)
    p=budget(n);B=p['total'];k=p['reader'];m=p['per_page_cap']
    rank=[sorted(range(j*R,(j+1)*R),key=lambda x:(-w[x],x)) for j in range(n)]
    head=[row[:m] for row in rank]
    bank=sorted([v for r in head for v in r],key=lambda v:(-w[v],v))
    preview=[sorted(r[:p['per']]) for r in rank]
    gallery=sorted(sorted(range(R*n),key=lambda x:(-w[x],x))[:B])
    even=[B//n+int(i<B%n) for i in range(n)]
    balanced=sorted(x for i,r in enumerate(rank) for x in r[:even[i]])
    grid=grid_order()
    uniform=sorted(i*R+v for i in range(n) for v in grid[:even[i]])
    early=[sorted(r[:k]) for r in rank]
    restricted=[sorted(head[i]+[v for v in bank if v//R!=i][:k-m]) for i in range(n)]
    pure=[sorted(r) for r in head]
    for j in range(n):
        assert set(preview[j])<=set(pure[j])<=set(early[j])
        assert set(pure[j])==set(early[j])&set(restricted[j])
        assert len(early[j])==len(restricted[j])==384
    return dict(preview=preview,vit=gallery,balanced=balanced,grid=uniform,early=early,restricted=restricted,pure=pure)

def ranking(scores):
    assert all(isfinite(x) for x in scores)
    return sorted(range(len(scores)),key=lambda i:(-scores[i],i))

def routed(bank,order):
    a,b=order[:2]
    z={k:bank[k][a] for k in ('early','restricted','pure')}
    z['two']=sorted(bank['pure'][a]+bank['pure'][b])
    return z

def wrong(t,n):return (t+n//2)%n
