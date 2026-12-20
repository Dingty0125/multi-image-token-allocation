"""Separate suffix masking from boosting on the original two-page prefix."""
from hashlib import sha256
import json
import math

from balanced_design import distinct
from native_pairs_design import masks
from spatial_priority import order

LIMIT=32
WIDTH=384
HALF=192
# First-page count and prefix sum, then each suffix sum separately.
# The prefix is unchanged on the four cells O, D, U and Z.
GRID="c"
DIAGONAL=(0,8)
PROFILES=((384,384,384,0),(336,336,336,48),(336,336,336,0),(336,336,384,48),
          (336,336,384,0),(336,336,96,288),(336,336,360,24),(336,336,372,12))
POSITIONS=((16,8,13,7,5,6,14,15),(10,0,4,2,3,1,11,12))


def oriented(profile,slot):
    k,h,s,t=profile
    return (WIDTH-k,WIDTH-h,t,s) if slot else profile


def build():
    raw=[None]*18
    for slot,positions in enumerate(POSITIONS):
        for i,profile in zip(positions,PROFILES,strict=True):
            assert raw[i] is None
            raw[i]=oriented(profile,slot)
    for i in DIAGONAL:
        assert raw[i+9] is None
        raw[i+9]=raw[i]
    return tuple(raw)


ROWS=build()
PREFIX=tuple(row[:2] for row in ROWS)
TWINS=tuple((PREFIX.index(k),i) for i,k in enumerate(PREFIX) if PREFIX.index(k)!=i)
assert len(ROWS)==18 and len(set(ROWS))==16 and len(TWINS)==14
assert tuple(i for i in range(9) if ROWS[i]==ROWS[i+9])==DIAGONAL
assert all((k==h==s and t==WIDTH-k) if k in (0,WIDTH) else k==h and 0<=s<=WIDTH and 0<=t<=WIDTH for k,h,s,t in ROWS)
assert [i for i,(_,_,s,t) in enumerate(ROWS) if s+t!=WIDTH]==[2,4,7,13]


def selected(slot):
    """Hard, O, D, U, Z and three repeated controls in predicted-page coordinates."""
    if type(slot) is not int or slot not in (0,1):raise ValueError("page index")
    return tuple(ROWS.index(oriented(p,slot)) for p in PROFILES)


assert all(selected(s)==POSITIONS[s] for s in (0,1))
assert {ROWS[i] for j in (0,1) for i in selected(j)}==set(ROWS)


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def questions(entries):
    """One distinct input per identical question byte string on the same ordered pages."""
    keys=[sha256(body.encode()).hexdigest() for body in entries]
    ix=distinct(keys)
    first={}
    for i,j in enumerate(ix):
        assert entries[first.setdefault(j,i)]==entries[i]
    return ix,list(first.values()),keys


def layout(weights):
    if weights is None:
        n=405
        local=order(9,9,5)
        ranks=[[n*j+i for i in local] for j in (0,1)]
    else:
        n=768
        assert len(weights)==2 and all(len(row)==n and all(math.isfinite(v) and v>=0 for v in row)
                                       for row in weights)
        ranks=[sorted(range(j*n,(j+1)*n),key=lambda i:(-vals[i%n],i))
               for j,vals in enumerate(weights)]
    grid=[sorted(ranks[0][:k]+ranks[1][:WIDTH-k]) for k,_,_,_ in ROWS]
    earlier=masks(weights)["rows"]
    for row,(k,_,_,_) in zip(grid,ROWS,strict=True):
        assert len(row)==WIDTH and sorted(set(row))==row and 0<=row[0] and row[-1]<2*n
        assert sum(x<n for x in row)==k
        assert row==earlier[(48,192,336,384,0).index(k)]
    return grid


def recipe(order,pre):
    assert type(pre) is bool and sorted(order)==list(range(18))
    actions=[]
    for row,j in enumerate(order):
        k,h,s,t=ROWS[j]
        use=h if pre else s
        actions.append((row,use,WIDTH-h if pre else t))
    return actions


def stopped(ids,gaps,eos,limit=LIMIT):
    assert eos and type(limit) is int and 1<=limit<=LIMIT
    assert all(type(x) is int and x>=0 for x in eos)
    assert 1<=len(ids)<=limit and len(ids)==len(gaps)
    assert all(type(x) is int and x>=0 for x in ids)
    assert all(type(g) in (float,int) and math.isfinite(g) and g>=0 for g in gaps)
    assert not set(ids[:-1]).intersection(eos)
    cap=ids[-1] not in eos
    assert not cap or len(ids)==limit
    return int(cap),int(gaps[0]==0),int(0 in gaps)
