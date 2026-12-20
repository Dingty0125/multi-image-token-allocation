"""Single named receipt tasks; all dataset partitions, deterministic prompts, exact scoring and mask plans."""
import json,string,re,unicodedata,random,math
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256

SEED=261216
NAMES=tuple(string.ascii_uppercase)
H,W=24,16
R=H*W
BASIC='What is the total amount on this receipt? Answer with the amount only.'
SUFFIX=' Answer with the amount only.'
GENERIC='Describe these images in detail.'
SOURCES=('test','validation','train')
def code(*s):
    return sha256('|'.join(map(str,(SEED,)+s)).encode('utf8')).hexdigest()

def amount(x):
    # Return an integer count of hundredths. No floating-point tolerance.
    if not isinstance(x,str) or len(x)>120:return None
    s=' '.join(unicodedata.normalize('NFKC',x).strip().lower().split())
    s=re.sub(r'^(rp\.?|idr)\s*','',s)
    s=re.sub(r'\s*(?:rp\.?|idr)$','',s)
    s=re.sub(r'[,.]-$','',s).strip()
    if s.endswith('.'):s=s[:-1]
    if not re.fullmatch(r'[0-9]+(?:[,. ][0-9]+)*',s):return None
    parts=re.split('[,. ]',s)
    sep=re.findall('[,. ]',s)
    dec='00'
    if len(parts)>=2 and sep[-1]!=' ' and len(parts[-1]) in (1,2):
        dec=parts.pop().ljust(2,'0')
        mark=sep.pop()
        if mark in sep:return None
    if sep and (len(set(sep))!=1 or len(parts[0])>3 or any(len(t)!=3 for t in parts[1:])):return None
    return int(''.join(parts))*100+int(dec)

def eligible(meta):
    out=defaultdict(list);counts={};seen=set()
    for split in SOURCES:
        keep=out[split];counter=Counter()
        for r in sorted((z for z in meta['rows'] if z['split']==split),key=lambda z:(z['file'],z['idx'])):
            counter['rows']+=1
            if r['uid'] in seen:counter['duplicate']+=1;continue
            seen.add(r['uid'])
            if len(r['totals'])!=1:counter['not_one_total']+=1;continue
            if amount(r['totals'][0]) is None:counter['non_numeric']+=1;continue
            counter['kept']+=1
            keep.append(r)
        keep.sort(key=lambda r:code('cord-order',split,r['uid']))
        counts[split]=dict(counter)
    return out,counts

def galleries(meta,split,n,offset=0,limit=0,rounds=1):
    assert n in (2,4,8,16) and split in SOURCES and rounds in (1,2,4)
    if n==2:rounds=2
    data,counts=eligible(meta)
    rows=data[split];res=[]
    for start in range(0,len(rows)-n+1,n):
        items=rows[start:start+n]
        name=code('gallery',split,n,*(r['uid'] for r in items))
        rng=random.Random(int(code('legend',name),16))
        perms=[]
        while len(perms)<rounds:
            a=rng.sample(range(n),n)
            if a not in perms:perms.append(a)
        res.append((name,items,perms))
    if limit:return res[offset:offset+limit]
    return res[offset:]

def text(perm,j):
    row=', '.join(NAMES[i] for i in perm)
    return f'The attached receipts correspond in order to claims {row}.\nWhat is the total amount for claim {NAMES[j]}?'+SUFFIX

def resolve(prompt):
    match=re.fullmatch(r'The attached receipts correspond in order to claims ([A-Z](?:, [A-Z])+)\.\nWhat is the total amount for claim ([A-Z])\? Answer with the amount only\.',prompt)
    assert match
    names=match[1].split(', ')
    assert len(set(names))==len(names)
    return names.index(match[2])

def route_instruction(prompt):
    return prompt.removesuffix(SUFFIX)+'\nWhich attachment number is needed to answer the question? Count positions from 1 in the listed order. Reply with only the digit.'

def proof(perm,ids,label_ids):
    n=len(perm)
    assert sorted(perm)==list(range(n)) and len(ids)==n and len(set(map(len,ids)))==1
    assert len(label_ids)==len(set(label_ids))==n
    named=set(label_ids)
    ix=[j for j,t in enumerate(ids[0]) if t in named]
    assert len(ix)==n+1,ix
    for j,r in enumerate(ids):
        assert [r[q] for q in ix]==[label_ids[p] for p in perm+[j]]
        assert [t for t in r if t not in named]==[t for t in ids[0] if t not in named]
        assert all(a==b for z,(a,b) in enumerate(zip(r,ids[0])) if z!=ix[-1])
    template=[-1 if t in named else t for t in ids[0]]
    return dict(n=len(ids[0]),switches=ix,template=template,route=[perm.index(j) for j in range(n)])

def thin_order():
    # At 1/2,1/4,1/8,1/16 use a regular staggered lattice over the whole canvas.
    def order(t):
        row,col=divmod(t,W)
        return ((row+col)%2,row%2,(row//2+col//2)%2,(row//2)%2,t)
    return sorted(range(R),key=order)

def divisors(n):
    return tuple(2**j for j in range(1,int(math.log2(n))+1))

def cover_list(n,k):
    return [2**i for i in range(1,16) if 2**i*k<n*R]

def late(order,target,k,K):
    # max possible target coverage inside the fixed first K. Only rank and resolved page are used.
    init=order[:K]
    own=[i for i in init if i//R==target]
    other=[i for i in init if i//R!=target]
    return sorted((own+other)[:k])

def plan(ranks,j,target,language,n,k):
    assert k in (R,R//2,R//4) and k%n==0
    grid=thin_order()[:k//n]
    power=cover_list(n,k)
    out={'grid':sorted(t+R*p for t in grid for p in range(n))}
    for s in ('anchor','native','causal','context','generic','last'):
        out[s]=sorted(ranks[s][j][:k])
    first=ranks['native'][j]
    out.update({f'late{b}':late(first,target,k,k*b) for b in power})
    out['early']=late(first,target,k,n*R)
    out['opposite']=late(first,(target+n//2)%n,k,n*R)
    out['language']=late(first,language,k,n*R)
    out['balanced']=sorted(i for p in range(n) for i in [q for q in first if q//R==p][:k//n])
    # High-information version of the image-only cosine control with the same perfect resolver.
    b=min(2*k,R*n)
    out['anchor_late']=late(ranks['anchor'][j],target,k,b)
    # Pooled even-odd selection already assessed on single-chart controls.
    for name,p in out.items():
        assert len(p)==len(set(p))==k and 0<=p[0]<=p[-1]<n*R
        if name=='early' and k==R:assert p==list(range(R*target,R*target+R))
    return out

def grade(pred,r):
    label=r['totals'][0];a=amount(label)
    assert a is not None
    return dict(correct=int(amount(pred)==a),strict=int(pred.strip().casefold()==label.strip().casefold()))
