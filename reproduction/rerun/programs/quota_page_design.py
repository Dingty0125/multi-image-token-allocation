"""Suffix menu on the ordinary two-page prefix, plus the all-sites control."""
from hashlib import sha256
import json
import math

from balanced_design import distinct
from native_pairs_design import masks
from spatial_priority import order

LIMIT=32
WIDTH=384
HALF=192
# First-page count, prefix sum and suffix sum. Both layouts, without labels.
# Prefix weights are unit. Suffix units across the two pages sum to 384.
import os

GRID=os.environ["PAGE_MENU_GRID"]
EXTRA={"a":(96,192,288,360,372),"b":(96,0,12,24,48)}[GRID]
DIAGONAL=(0,8)
FIRST=(6,7,13,14,15)
SECOND=(1,2,4,11,12)
MENU=tuple(sorted(EXTRA+(336,384)))

def build():
    raw=[None]*18
    def put(index,k,s):
        assert raw[index] is None and k in (0,48,336,384)
        raw[index]=(k,k,s)
    for j in (0,9):put(j,48,48)
    for j in (8,17):put(j,336,336)
    put(10,0,0)
    put(16,384,384)
    put(3,48,0)
    put(5,336,384)
    for s,i,j in zip(EXTRA,FIRST,SECOND,strict=True):
        put(i,336,s)
        put(j,48,384-s)
    return tuple(raw)


ROWS=build()
PREFIX=tuple(row[:2] for row in ROWS)
TWINS=tuple((PREFIX.index(k),i) for i,k in enumerate(PREFIX) if PREFIX.index(k)!=i)
assert len(ROWS)==18 and len(set(ROWS))==16 and len(TWINS)==14
assert tuple(i for i in range(9) if ROWS[i]==ROWS[i+9])==DIAGONAL
assert all((k==h==s) if k in (0,WIDTH) else k==h and 0<=s<=WIDTH for k,h,s in ROWS)


def selected(slot):
    """Select Hard first, then the increasing quotas, first appearance of each."""
    if type(slot) is not int or slot not in (0,1):raise ValueError("page index")
    rules=((384,384,384),)+tuple((336,336,s) for s in MENU)
    return tuple(ROWS.index(tuple(384-t if slot else t for t in row)) for row in rules)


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
    grid=[sorted(ranks[0][:k]+ranks[1][:WIDTH-k]) for k,_,_ in ROWS]
    earlier=masks(weights)["rows"]
    for row,(k,_,_) in zip(grid,ROWS,strict=True):
        assert len(row)==WIDTH and sorted(set(row))==row and 0<=row[0] and row[-1]<2*n
        assert sum(x<n for x in row)==k
        assert row==earlier[(48,192,336,384,0).index(k)]
    return grid


def recipe(order,pre):
    assert type(pre) is bool and sorted(order)==list(range(18))
    actions=[]
    for row,j in enumerate(order):
        k,h,s=ROWS[j]
        use=h if pre else s
        actions.append((row,use,WIDTH-use))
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
