"""Fixed 384-site two-page experiment, including both empty-span orientations."""
from hashlib import sha256
import json
import math

from balanced_design import distinct
from native_pairs_design import masks
from spatial_priority import order

LIMIT=32
WIDTH=384
HALF=192
DIAGONAL=(0,4,8)

# First-page site count and nominal sums before and after the question boundary.
# The other page gets the complement in each column. All 18 rows are measured.
EIGHTHS=((1,1,1),(4,4,0),(1,4,0),(1,1,0),(4,4,4),(7,7,8),(7,4,8),(4,4,8),(7,7,7),
         (1,1,1),(0,0,0),(1,4,1),(4,4,1),(4,4,4),(4,4,7),(7,4,7),(8,8,8),(7,7,7))
ROWS=tuple(tuple(48*t for t in r) for r in EIGHTHS)
PREFIX=tuple(row[:2] for row in ROWS)
TWINS=tuple((PREFIX.index(k),i) for i,k in enumerate(PREFIX) if PREFIX.index(k)!=i)
assert len(ROWS)==18 and len(set(ROWS))==15 and len(TWINS)==11
assert tuple(i for i in range(9) if ROWS[i]==ROWS[i+9])==DIAGONAL
assert all((k==h==s) if k in (0,WIDTH) else 0<h<WIDTH for k,h,s in ROWS)


def indices(slot,ratio=7):
    """B, 001, Keep, H, 101, X, O, Z. Select the first copy of each anchor."""
    if type(slot) is not int or slot not in (0,1):raise ValueError("page index")
    if type(ratio) is not int or ratio!=7:raise ValueError("quota ratio")
    rules=((4,4,4),(4,4,7),(4,4,8),(8,8,8),(7,4,7),(7,4,8),(7,7,7),(7,7,8))
    return tuple(EIGHTHS.index(tuple(8-t if slot else t for t in row)) for row in rules)


def selected(slot):
    return indices(slot)


assert selected(0)==(4,14,7,16,15,6,8,5)
assert selected(1)==(4,12,1,10,11,2,0,3)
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
