"""Tied continuations of the same greedy selection history. Inputs are spatial indices and feature weights."""
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from spatial_priority import order
from fraction_design import schedule

TAGS=('G','A','J')
BANKS=('G','A')
DIRECT=tuple(a+b for a in TAGS for b in TAGS)+('GO0','GO1','AO0','AO1','SS')
WIDTHS=(384,)
T=123


@lru_cache(None)
def prefix():
    steps=order(24,16)
    assert steps[T-1]==376 and steps[T:]==tuple(sorted(steps[T:]))
    return steps[:T]


@lru_cache(None)
def salted():
    def key(j):return (sha256(('261270|'+str(j)).encode('ascii')).hexdigest(),j)
    return tuple(sorted(range(384),key=key))


def rankings(salient):
    assert sorted(salient)==list(range(384))
    p=prefix()
    seen=set(p)
    def extend(s):return p+tuple(i for i in s if i not in seen)
    result={'G':order(24,16),'A':extend(salient),'J':extend(salted()),'S':tuple(salient)}
    for t in TAGS:assert sorted(result[t])==list(range(384)) and result[t][:T]==p
    return result


def design(weights):
    assert len(weights)==2 and all(len(w)==384 and all(map(isfinite,w)) for w in weights)
    r=[rankings(sorted(range(384),key=lambda j:(-w[j],j))) for w in weights]
    f=schedule(384,384)
    assert f['sizes']==[192,336,48]
    images=[]
    for name in DIRECT:
        if len(name)==2:a,b,n=name[0],name[1],192
        else:a=b=name[0];n=f['sizes'][1+int(name[-1])]
        mask=sorted(r[0][a][:n])+sorted(384+j for j in r[1][b][:384-n])
        assert mask==sorted(set(mask)) and len(mask)==384 and sum(i<384 for i in mask)==n
        images.append(mask)
    lookup={t:[DIRECT.index(t+t),DIRECT.index(t+'O0'),DIRECT.index(t+'O1')] for t in BANKS}
    assert lookup=={'G':[0,9,10],'A':[4,11,12]}
    return dict(k=384,schedule=f,images=images,lookup=lookup)


def parent_matches(cfg,base):
    low,high=base
    assert (low['k'],high['k'])==(96,384)
    assert high['schedule']==cfg['schedule']
    for i,j in enumerate([0,9,10]):
        assert cfg['images'][j]==high['images'][9+i]
        x=low['images'][9+i]
        for tag in BANKS:assert set(x)<set(cfg['images'][cfg['lookup'][tag][i]])
        assert sum(v<384 for v in x)==[48,84,12][i]
        for side in (0,1):
            piece=[v%384 for v in x if v//384==side]
            assert piece==sorted(prefix()[:len(piece)])
    assert cfg['images'][13]==high['images'][0]
    return True
