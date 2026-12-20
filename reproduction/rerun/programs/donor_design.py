"""Two-pair blocks and feature transfers based on digests and rankings alone."""
from hashlib import sha256
from math import isfinite
import re

STATES=('original','headA','headB','addedA','addedB','bothA','bothB')
SEGMENTS=('head','added','both')
WEIGHTS=('C','O')
TAG='vtc-donor-261230|'
N=384
CAP=24


def assign(pairs):
    """Receive only the two SHA-256 image identifiers per pair. Preserve the recipient pair order."""
    assert len(pairs)>0 and len(pairs)%2==0
    assert all(len(r)==2 for r in pairs)
    ids=[x for row in pairs for x in row]
    assert len(set(ids))==len(ids) and all(re.fullmatch('[a-f0-9]{64}',x) for x in ids)
    hashes=[sha256((TAG+'|'.join(sorted(u))).encode('utf-8')).hexdigest() for u in pairs]
    assert len(hashes)==len(set(hashes))
    rank=sorted(range(len(pairs)),key=lambda j:hashes[j])
    return [rank[j:j+2] for j in range(0,len(rank),2)]


def priority(values):
    assert len(values)==N and all(isfinite(v) and v>=0 for v in values)
    return sorted(range(N),key=lambda i:(-values[i],i))


def rules():
    rows=[];order=[]
    for d in [0,1]:
        for name in STATES:
            position=len(order)
            order.append([d,name])
            rows.extend([[position,192,192],[position,*([336,48][::1-2*d])]])
    assert len(order)==14 and len(rows)==28
    return dict(order=order,actions=rows,anchors=list(range(1,28,2)))


def transfers(recipient,donors):
    """Arrays contain saliency values. Donors are sorted by image digest, recipients by display."""
    assert len(recipient)==len(donors)==2
    rank=list(map(priority,[*recipient,*donors]))
    layouts=[]
    for d,state in rules()['order']:
        rival=1-d
        keep=sorted([d*N+v for v in rank[d][:336]]+[rival*N+v for v in rank[rival][:48]])
        changed={}
        if state!='original':
            seg=state[:-1]
            idx=2+'AB'.index(state[-1])
            for chunk,u,v in [('head',0,12),('added',12,48)]:
                if seg in ('both',chunk):
                    dest=sorted(rank[rival][u:v])
                    src=sorted(rank[idx][u:v])
                    for a,b in zip(dest,src,strict=True):
                        changed[rival*N+a]=idx*N+b
        source=[changed.get(k,k) for k in keep]
        count={'head':12,'added':36,'both':48}.get(state[:-1],0)
        assert sorted(keep)==keep and len(keep)==len(set(keep))==384
        assert len(source)==len(set(source))==384
        assert sum(a!=b for a,b in zip(keep,source))==len(changed)==count
        assert all((k==x) or (k//N==rival and 2*N<=x<4*N) for k,x in zip(keep,source))
        layouts.append(dict(keep=keep,source=source))
    return layouts
