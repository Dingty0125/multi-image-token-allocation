"""Two predeclared quota ratios and two meanings of neutral on native page pairs."""
from hashlib import sha256
import json
import math

from balanced_design import distinct
from native_pairs_design import masks
from spatial_priority import order

LIMIT=32
WIDTH=384
HALF=192
RATIOS=(7,3)
CODES=("111","100","101","001","000","001","101","100","111")
DIAGONAL=(4,)


def block(ratio):
    """First-page counts, prefix sums and suffix sums. Reverse direction at B."""
    assert type(ratio) is int and ratio in RATIOS
    low,rem=divmod(WIDTH,ratio+1)
    assert not rem
    return tuple(tuple(HALF if bit=="0" else low if j<4 else WIDTH-low
                       for bit in code) for j,code in enumerate(CODES))


ROWS=tuple(item for r in RATIOS for item in block(r))
assert len(ROWS)==18 and len(set(ROWS))==17 and ROWS[4]==ROWS[13]==(192,192,192)
PREFIX=tuple(row[:2] for row in ROWS)
TWINS=tuple((PREFIX.index(k),i) for i,k in enumerate(PREFIX) if PREFIX.index(k)!=i)
assert len(TWINS)==9


def indices(slot,ratio):
    if type(slot) is not int or slot not in (0,1):raise ValueError("page index")
    if type(ratio) is not int or ratio not in RATIOS:raise ValueError("quota ratio")
    step=1-2*slot
    center=4+9*RATIOS.index(ratio)
    # B, M, C, R, O
    return tuple(center+step*i for i in (0,1,3,2,4))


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
        if k in (48,192,336):assert row==earlier[(48,192,336).index(k)]
    return grid


def recipe(order,pre):
    assert sorted(order)==list(range(18))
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
