"""RI-Prune equations for two receipts and ordered questions with the same token multiset."""
from itertools import product
import re
import numpy as np
from polar_design3 import parse,base
from fraction_design import schedule
from spatial_priority import order

DIM=384
PROTOTYPES=16
EPS=1e-6
WIDTHS=(96,384)
BAL=tuple(map(''.join,product('SGR',repeat=2)))
COMMON=BAL+('SO0','SO1','RO0','RO1','Pool')
R_KEYS=('RR','RO0','RO1')
REPEATED={'SS':0,'SG':3,'GS':6,'GG':9,'SO0':1,'SO1':2}
SIZES=(12,48,84,96,192,336)
POLAR=('with','without')


def transform(text):
    src,name,negative=parse(text)
    assert src=='cord'
    tail=base('cord',None)
    assert text==f'Use the receipt {POLAR[negative]} "{name}". '+tail
    alt=f'Use the receipt {POLAR[negative]} "{name}", not the receipt {POLAR[1-negative]} "{name}". '+tail
    assert canonical(alt)==text
    return alt


def canonical(alt):
    m=re.fullmatch(r'Use the receipt (with|without) "([^"]+)", not the receipt (with|without) "([^"]+)"\. (.+)',alt)
    assert m and m[1]!=m[3] and m[2]==m[4] and m[5]==base('cord',None)
    return f'Use the receipt {m[1]} "{m[2]}". '+m[5]


def same_bag(a,b):
    assert sorted(a)==sorted(b) and a!=b
    i,j=[k for k,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
    assert a[i]==b[j] and a[j]==b[i]
    return [i,j]


def norm(x):
    assert x.dtype==np.float32 and x.ndim==2
    width=np.sqrt(np.sum(x*x,axis=1,keepdims=True))
    assert (width>0).all() and np.isfinite(width).all()
    return x/width


def cosine(x,y):
    # Compute each dot product with the same reduction independent of its column.
    return np.einsum('id,jd->ij',x,y,optimize=False)


def priority(visual,query):
    """Both sources in display order. Inputs are unnormalized post-projector features and user embeddings."""
    assert len(visual)==2*DIM and len(query)>0 and query.shape[1]==visual.shape[1]
    d=visual.shape[1]
    v=norm(visual)
    q=norm(query)
    r=cosine(v,q).max(1)
    p=norm(visual.reshape(2*PROTOTYPES,DIM//PROTOTYPES,d).mean(1))
    c=[];u=[];counts=[];member=[]
    for i,a in enumerate(np.split(v,2)):
        proto=np.split(p,2)
        c.append(cosine(a,proto[1-i]).max(1))
        own=cosine(a,proto[i])
        idx=own.argmax(1)
        num=np.bincount(idx,minlength=PROTOTYPES)
        freq=num[idx].astype(np.float32)
        u.append(np.maximum(own[np.arange(DIM),idx],0)*np.log(np.float32(DIM)/freq))
        counts.append(num.tolist());member.extend(idx.tolist())
    raw=np.stack((r,np.concatenate(c),np.concatenate(u)))
    z=(raw-raw.mean(1,keepdims=True))/(raw.std(1,keepdims=True)+np.float32(EPS))
    scores=z[0]+z[1]+z[2]
    assert raw.shape==(3,2*DIM) and scores.dtype==np.float32 and np.isfinite(scores).all()
    return dict(raw=raw.tolist(),counts=counts,member=member,scores=scores.tolist())


def ranks(scores):
    assert len(scores)==2*DIM and np.isfinite(scores).all()
    return sorted(range(2*DIM),key=lambda i:(-scores[i],i))


def views(scores):
    p=ranks(scores)
    return p,[[v for v in p if v//DIM==s] for s in (0,1)]


def independent(visual,query,record):
    """Development only. Use double-precision pairwise cosines and a separate count calculation."""
    x,y=visual.astype('d'),query.astype('d')
    def sim(a,b):
        return (a@b.T)/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
    r=np.max(sim(x,y),axis=1)
    p=np.array([a.sum(0)/24. for a in np.split(x,32)])
    z=sim(x,p)
    c=[];u=[];member=[]
    for i in (0,384):
        group=z[i:i+384]
        inner,outer=np.split(group,2,axis=1)[::(1 if not i else -1)]
        c.extend(np.max(outer,axis=1))
        chosen=np.argmax(inner,axis=1).tolist()
        member.extend(chosen)
        u.extend(max(0.,s)*np.log(384./chosen.count(j)) for s,j in zip(inner.max(1),chosen,strict=True))
    raw=np.array([r,c,u])
    s=sum((v-v.mean())/(np.sqrt(np.mean((v-v.mean())**2))+1.e-6) for v in raw)
    right=sorted(range(len(s)),key=lambda j:(-s[j],j))
    left=ranks(record['scores'])
    change={}
    for side in (0,1,2):
        a,b=([j for j in src if side==2 or j//384==side] for src in (left,right))
        for k in (WIDTHS if side==2 else SIZES):
            change[f'{side}.{k}']=len(set(a[:k])-set(b[:k]))
    return dict(changed=change,member=sum(a!=b for a,b in zip(member,record['member'],strict=True)),
                raw=np.max(np.abs(raw-np.array(record['raw'])),axis=1).tolist(),
                score=float(np.max(np.abs(s-np.array(record['scores'])))))


def menu(k):
    assert k in WIDTHS
    return COMMON+(('R0','R1') if k==96 else ())


def design(sal,scores):
    assert len(sal)==2 and all(len(a)==DIM for a in sal)
    whole,r=views(scores)
    s=[sorted(range(i*DIM,(i+1)*DIM),key=lambda j:(-a[j%DIM],j)) for i,a in enumerate(sal)]
    g=[[j+i*DIM for j in order(24,16,1)] for i in (0,1)]
    look={'R':r,'S':s,'G':g}
    cfg=[]
    for k in WIDTHS:
        plan=schedule(DIM,k)
        x={a:sorted(look[a[0]][0][:k//2]+look[a[1]][1][:k//2]) for a in BAL}
        for t in ('S','R'):
            for j,n in enumerate(plan['sizes'][1:]):
                x[t+'O'+str(j)]=sorted(look[t][0][:n]+look[t][1][:k-n])
        x['Pool']=sorted(whole[:k])
        if k==96:
            x['R0']=sorted(r[0][:k]);x['R1']=sorted(r[1][:k])
        assert tuple(x)==menu(k)
        assert all(len(set(idx))==k and min(idx)>=0 and max(idx)<2*DIM for idx in x.values())
        if cfg:assert all(set(cfg[0]['images'][a])<set(x[a]) for a in COMMON)
        cfg.append(dict(k=k,images=x,schedule=plan))
    return cfg
