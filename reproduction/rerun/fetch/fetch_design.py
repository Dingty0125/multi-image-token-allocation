"""Predeclared two-page retrieval, visual sources and suffix weights. No answer or target inputs."""
from fractions import Fraction as F
from math import ceil, isfinite
from statistics import median

SIZE = 768
LEVELS = (0, 1, 2, 4, 8, 12, 14, 15, 16)
ACTIONS = [('U', j) for j in LEVELS] + [('X', j) for j in LEVELS] + [('V', 8), ('V', 14), ('Hard', 16)]
NAMES = [mode + str(j) for mode, j in ACTIONS]
ROWS = ('U','V','X','Hard')
NATIVE = (4,19,15,20)
LIMIT = 32
EOS = (151643, 151645)
PANELS = ('external','long')
TOTAL = {'dev':(2,28,4,2), 'panel':(519,9846,2382,2393)}
PARENT = {'dev':'lfsm3','panel':'lfeval3'}


def select(scores):
    """Return the entire stable ranking, original pair order and winner in that order."""
    assert len(scores)>=2 and all(isfinite(x) for x in scores)
    order=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
    pair=sorted(order[:2])
    return order,pair,pair.index(order[0])


def layouts(ranks,winner):
    """Physical indices and feature source indices live in the concatenated original grid."""
    assert type(winner) is int and winner in (0,1)
    assert len(ranks)==2 and all(sorted(row)==list(range(SIZE)) for row in ranks)
    def sites(a,b):
        lengths=(a,b) if winner==0 else (b,a)
        return [i+SIZE*j for j,lim in enumerate(lengths) for i in sorted(ranks[j][:lim])]
    u,v,h=sites(192,192),sites(336,48),sites(384,0)
    pool=[i for i in u if i//SIZE==winner]
    more=sorted(set(v)-set(u))
    assert len(pool)==192 and len(more)==144 and all(i//SIZE==winner for i in more)
    replace={p:pool[((2*j+1)*192)//288] for j,p in enumerate(more)}
    x=[replace.get(i,i) for i in v]
    assert len(replace)==len(set(replace.values()))==144
    assert len(set(x))==240 and set(x)==set(u)&set(v)
    assert sum(p!=q for p,q in zip(v,x,strict=True))==144
    assert all(len(z)==384 and z==sorted(set(z)) for z in (u,v,h))
    return [u,v,v,h],[u,v,x,h]


def branch(winner,permutation=(0,1,2,3)):
    assert winner in (0,1) and sorted(permutation)==list(range(4))
    steps=[]
    for mode,j in ACTIONS:
        m=24*j if winner==0 else 384-24*j
        steps.append((permutation.index(ROWS.index(mode)),m,384-m))
    assert len(steps)==21 and [ACTIONS[i] for i in NATIVE]==[('U',8),('V',14),('X',14),('Hard',16)]
    return steps


def positive(v):
    assert type(v) in (int,float) and v>0 and isfinite(v)
    return v


def forecast(d,setup,load,panels):
    """Two display records, each with two encodings and 2 x 3 steady-state readings."""
    assert type(d) is int and 0<d<=900 and set(panels)==set(PANELS)
    # Preserve the binary values actually measured. The two fixed floors
    # and 25% contingency are exact rational protocol constants.
    s=max(120,2*(F(positive(setup))+F(positive(load))))
    raw=s+900+300
    details={}
    for name,(slots,n) in zip(PANELS,((767,475),(1615,1918)),strict=True):
        row=panels[name]
        assert len(row['encodings'])==len(row['readings'])==2
        assert all(len(z)==3 for z in row['readings'])
        e=max(F(22,100),sum(F(positive(v)) for v in row['encodings'])/2)
        q=max(F(9,10),*(F(median(list(map(positive,z)))) for z in row['readings']))
        raw+=slots*e+n*q
        details[name]=dict(E=float(e),Q=float(q),images=float(slots*e),reading=float(n*q))
    p=120+ceil(F(5,4)*raw)
    return dict(D=d,P=p,S=float(s),R=900,panels=details,raw=float(raw),exact=str(raw),
                remaining=7200-d,fits=(d+p<=7200))
