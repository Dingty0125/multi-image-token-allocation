"""Paired native two-page controls. No preview, annotation or grader enters these definitions."""
from hashlib import sha256
import json
import math

from balanced_design import distinct
from native_pairs_design import masks, RULES, orientation

LIMIT=32
LEVELS=(48,192,336)
WIDTH=384
ROWS=tuple((start,k,s) for start in "PQ" for k in LEVELS for s in LEVELS)
DIAGONAL=(0,4,8)
# All Q prefix rows at the same count match, as does the unit-weight P row.
TWINS=tuple((a,9+i) for a in DIAGONAL for i in range(a//4*3,a//4*3+3))
assert tuple((k,s) for _,k,s in ROWS[:9])==tuple((LEVELS[j],m) for j,m,_ in RULES[:9])
assert len(ROWS)==18 and len(TWINS)==9


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def pair_indices(slot):
    if type(slot) is not int or slot not in (0,1):raise ValueError("predicted page")
    b,m,c,o=(4,5,7,8) if slot==0 else (4,3,1,0)
    assert tuple(orientation(slot)[k] for k in "BMCO")==(b,m,c,o)
    return b,m,c,o


def questions(entries):
    """One distinct input per identical question byte string on the same ordered pages."""
    keys=[sha256(body.encode()).hexdigest() for body in entries]
    ix=distinct(keys)
    first={}
    for i,j in enumerate(ix):
        assert entries[first.setdefault(j,i)]==entries[i]
    return ix,list(first.values()),keys


def layout(weights):
    n=768 if weights is not None else 405
    plan=masks(weights)
    grid=[plan["rows"][LEVELS.index(k)] for _,k,_ in ROWS]
    for row,(_,k,_) in zip(grid,ROWS,strict=True):
        assert len(row)==WIDTH and sorted(set(row))==row and 0<=row[0] and row[-1]<2*n
        assert sum(x<n for x in row)==k
    return grid


def recipe(order,pre):
    assert sorted(order)==list(range(18))
    actions=[]
    for row,j in enumerate(order):
        start,k,s=ROWS[j]
        use=k if pre and start=="Q" else s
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
