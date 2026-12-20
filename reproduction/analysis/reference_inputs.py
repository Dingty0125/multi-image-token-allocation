"""Common response classes across all orientations, readers and both display orders."""
from collections import Counter
from math import isfinite
from . import arrival_inputs as page

METRICS=('default.score','default.exact','literal.score','literal.exact')
MODELS=('3','7','s')
ACTIONS=('ratio0','ratio1','one0','one1','b384','b576','b768','dense')
KEYS=tuple((j,m,k) for j in (0,1) for m in MODELS for k in ACTIONS)
INDEX={key:i for i,key in enumerate(KEYS)}
SCALE=2**53


def folder(root):
    return root/'arrival'/'responses.json.gz'


def fixed(x):
    # All source grades in [1/2,1] have a binary64 denominator that divides 2^53.
    assert isfinite(x) and (x==0 or .5<=x<=1) and x==float(x)
    a,b=float(x).as_integer_ratio()
    assert SCALE%b==0
    return a*(SCALE//b)


def raw_scores(call):
    page.known.graded(call)
    a,b=map(fixed,call[:2])
    return (a,int(a==SCALE)*SCALE,b,int(b==SCALE)*SCALE)


def maximum(call):
    blank=call[7]
    reserved=call[6]
    return (SCALE*(1-blank-reserved),)*2+(SCALE*(1-blank),)*2


def classes(entry,displays,i):
    assert set(entry)=={'ids','similarity'}
    labels=entry['ids']
    assert len(labels)==len(KEYS)==48
    assert all(type(k) is int for k in labels)
    assert list(dict.fromkeys(labels))==list(range(len(set(labels))))
    info={}
    for pos,(j,m,k) in enumerate(KEYS):
        call,=displays[j]['questions'][i]['readers'][m]['calls'][k]
        record=raw_scores(call),maximum(call)
        assert info.setdefault(labels[pos],record)==record
    n=len(info)
    edges=entry['similarity']
    assert edges==sorted(edges) and len({(i,j) for i,j,v in edges})==len(edges)
    scores=[[SCALE*int(r==s) for s in range(n)] for r in range(n)]
    for a,b,v in edges:
        assert type(a) is type(b) is int and 0<=b<a<n and .5<=v<1
        z=fixed(v)
        assert info[a][1][2] and info[b][1][2]
        assert z>min(info[a][0][2],info[b][0][2])
        scores[b][a]=scores[a][b]=z
    assert sum(x[1][2]==0 for x in info.values())<=1
    assert sum(x[1][0]<x[1][2] for x in info.values())<=1
    return labels,[info[j] for j in range(n)],scores


def validate(obj,views):
    assert set(obj)=={'version','items','order','calls'}
    assert obj['version']==1 and obj['order']==page.digest(views)
    assert tuple(tuple(k) for k in obj['calls'])==KEYS
    assert len(obj['items'])==476 and len(views)==238
    counts=Counter()
    for i,entry in enumerate(obj['items']):
        j=i//4
        both=views[2*j:2*j+2]
        assert [(q['group'],q['display']) for q in both]==[(j,0),(j,1)]
        ids,f,w=classes(entry,both,i%4)
        count=sum(bool(x[1][2]) for x in f)
        counts.update(requests=1,answers=len(ids),distinct=len(f),nonblank=count,
                      reserved=sum(x[1][0]<x[1][2] for x in f),ungraded_blank=len(f)-count,
                      related=sum(sum(0<v<SCALE for v in row) for row in w)//2)
    assert counts['answers']==22848
    return dict(counts)


def read(root=page.DATA):
    views,_=page.read('window',root)
    obj=page.known.pages.link.read(folder(root))
    return views,obj,validate(obj,views)

