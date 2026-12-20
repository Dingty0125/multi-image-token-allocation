"""Two pages, four requests. Separate page quotas from the priority within each page."""
import numpy as np
from window_design import cohort,digest,rank,schedule
from math import isfinite

N=768
P=16
D=1536
EPS=1.e-6
QUOTAS={'b384':(192,192),'ratio0':(336,48),'ratio1':(48,336)}
COLUMNS=tuple(QUOTAS)+tuple('r'+str(j)+'.'+k for j in range(4) for k in QUOTAS)
FILES=('place_design.py','place_pack.py','place_run.py')


def population(rows,dev):
    groups,donors,hit=schedule(rows,'window',dev)
    assert not donors and hit is None
    if dev:
        _,bank,_,first=cohort(rows)
        extra=[x for x in bank if x['qsha']!=first['row']['qsha']][:3]
        assert len(extra)==3
        queries=[first['row'],*extra]
        assert groups[0]['galleries'][0]['items']==queries[:1]
        # Use only the first two pages of the original development request.
        for g in groups[0]['galleries']:g['items']=queries
        assert digest(groups)=='6967503c003cce35f22a9b59e43c4ff233c4116dfb3bc61d1ce56066840f6563'
    assert len(groups)==(1 if dev else 119)
    for group in groups:
        a,b=group['galleries']
        assert a['items']==b['items'] and a['pages']==b['pages'][::-1]
        assert len(a['pages'])==len(set(a['pages']))==2
        assert len(a['items'])==len({x['qsha'] for x in a['items']})==4
    return groups


def unit(x):
    assert x.ndim==2 and x.dtype==np.float32
    d=np.sqrt(np.sum(x*x,axis=1,keepdims=True))
    assert np.isfinite(d).all() and (d>0).all()
    return x/d


def compare(x,y):
    return np.einsum('ik,jk->ij',x,y,optimize=False)


def standard(raw):
    assert raw.shape==(3,D) and np.isfinite(raw).all() and raw.dtype==np.float32
    z=(raw-raw.mean(1,keepdims=True))/(raw.std(1,keepdims=True)+np.float32(EPS))
    score=z[0]+z[1]+z[2]
    assert np.isfinite(score).all() and score.dtype==np.float32
    return score


def ranking(score):
    assert len(score)==D and all(isfinite(t) for t in score)
    return [sorted(range(i,i+N),key=lambda j:(-score[j],j)) for i in (0,N)]


def boundaries(score,orders):
    return [{str(k):float(score[row[k-1]])-float(score[row[k]]) for k in (48,192,336)}
            for row in orders]


def priority(features,words):
    assert features.ndim==2 and features.shape[0]==D and len(words)>0
    assert words.shape[1]==features.shape[1]
    # Raw prototypes average 48 unnormalized post-projector rows.
    proto=unit(features.reshape(2*P,N//P,-1).mean(1))
    visual=unit(features)
    query=compare(visual,unit(words)).max(1)
    cross=[];local=[];member=[];counts=[]
    for side,v in enumerate(np.split(visual,2)):
        a,b=np.split(proto,2)[::(1 if side==0 else -1)]
        cross.append(compare(v,b).max(1))
        similarity=compare(v,a)
        chosen=similarity.argmax(1)
        sizes=np.bincount(chosen,minlength=P)
        alignment=np.maximum(similarity[np.arange(N),chosen],0.)
        rarity=np.log(np.float32(N)/sizes[chosen].astype(np.float32))
        local.append(alignment*rarity)
        member.extend(chosen.tolist())
        counts.append(sizes.tolist())
    raw=np.stack([query,np.concatenate(cross),np.concatenate(local)])
    score=standard(raw).tolist()
    return dict(raw=raw.tolist(),member=member,counts=counts,scores=score,
                boundaries=boundaries(score,ranking(score)))


def audit64(features,query,rec):
    """Independent developmental computation, including fp64 membership sensitivity."""
    v=features.astype(np.float64)
    q=query.astype(np.float64)
    def cos(a,b):
        return (a@b.T)/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
    proto=np.stack([v[j:j+48].sum(0)/48 for j in range(0,1536,48)])
    bins=cos(v,proto)
    same=[];opposite=[];members=[];margins=[]
    for offset in (0,768):
        order=range(16) if offset==0 else range(16,32)
        other=range(16,32) if offset==0 else range(16)
        scores=bins[offset:offset+768]
        near=scores[:,order]
        choices=np.argmax(near,axis=1).tolist()
        members+=choices
        top=np.sort(near,axis=1)[:,-2:]
        margins.extend((top[:,1]-top[:,0]).tolist())
        same.extend(max(0.,s)*np.log(768./choices.count(j)) for s,j in zip(near.max(1),choices,strict=True))
        opposite.extend(scores[:,other].max(1))
    raw=np.stack((cos(v,q).max(1),opposite,same))
    scores=sum((t-t.mean())/(np.sqrt(((t-t.mean())**2).mean())+1.e-6) for t in raw)
    errors=np.max(np.abs(raw-np.array(rec['raw'])),axis=1)
    near=np.max(np.abs(scores-np.array(rec['scores'])))
    high=[sorted(range(j,j+768),key=lambda k:(-scores[k],k)) for j in (0,768)]
    low=ranking(rec['scores'])
    changed=[{str(k):sorted(set(u[:k])^set(v[:k])) for k in (48,192,336)}
             for u,v in zip(high,low,strict=True)]
    return dict(raw=errors.tolist(),score=float(near),swaps=changed,
                member=[[i,a,b,margins[i]] for i,(a,b) in enumerate(zip(members,rec['member'],strict=True)) if a!=b],
                order=digest(high),boundaries=boundaries(scores,high))


def bank(weights,records,dev):
    assert len(records)==4
    masks={}
    for prefix,lst in [('',rank(weights,2))]+[('r'+str(j)+'.',ranking(r['scores']))
                                             for j,r in enumerate(records)]:
        for key,quota in QUOTAS.items():
            ids=sorted(i for row,n in zip(lst,quota,strict=True) for i in row[:n])
            assert len(ids)==len(set(ids))==384 and min(ids)>=0 and max(ids)<D
            assert sum(i<N for i in ids)==quota[0]
            masks[prefix+key]=ids
    assert tuple(masks)==COLUMNS
    if dev:masks['dense']=list(range(D))
    return masks
