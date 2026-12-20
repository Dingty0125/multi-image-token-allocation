"""Onset at fixed and native image weights. All counts include the signed preview errors."""
from collections import Counter
from functools import lru_cache
from itertools import product
from hashlib import sha256
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data" / "receipts"
BLOCKS, N = 186, 1488
DRAW_SEED, DRAWS = 261398, 100000
CONDITIONS = ("QR", "PR", "QX", "PX")
PATHS = ("fixed", "native")
GRADES = ("score", "literal")
FIELDS = ("score", "literal", "cap", "first", "tie", "length")
F, R = "00110101", "01010011"
STAT = ("W", "S", "deltaH", "W_interaction")
LABELS = ("forward", "reverse", "other_common", "lost_low", "lost_high", "lost_both")


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def setting(k):
    return ("f1", "n1", "n4")[k]


def names():
    return [".".join((setting(k), str(d), v, a)) for k in range(3) for d in (0,1)
            for v in CONDITIONS for a in "BMCO"]


def bitstring(values):
    s = "".join(map(str, values))
    assert len(s) == len(values) and set(s) <= {"0", "1"}
    return s


def before(data):
    assert data["name"] == "rktrain3" and data["groups"] == BLOCKS
    assert data["columns"] == ["B","M0","M1","C0","C1","O0","O1"]
    assert data["rates"] == ["n1","n2","n3","n4","f1","f2","f3"]
    assert len(data["examples"]) == N
    records = []
    for i, a in enumerate(data["examples"]):
        slot = a["slot"]
        assert slot in (0,1) and a["annotated"] == (i%8//4 ^ i%4//2 ^ i%2)
        assert (a["group"],a["display"],a["prompt"]) == (i//8,i%8//4,i%4)
        items = {}
        for path,j in zip(PATHS,(4,0),strict=True):
            cells = [7*l+x for l in (j,3) for x in (0,1+slot,3+slot,5+slot)]
            def bits(label):
                return bitstring([a[label][c] for c in cells])
            items[path] = dict(score=bits("score"), literal=bits("exact"), cap=bits("cap"),
                               first=bits("tie"))
        records.append(dict(i=i, slot=slot, annotated=a["annotated"], **items))
    assert sum(r["slot"] != r["annotated"] for r in records) == 16
    return records


def cell(s):
    """-1 outside the gain set, otherwise neither, C, M or both."""
    assert len(s) == 4 and set(s) <= {"0","1"}
    return int(s[1:3], 2) if s[0] == "0" and s[3] == "1" else -1


def cells(s):
    return cell(s[:4]), cell(s[4:])


def freeze(records):
    fixed = [p["fixed"]["score"] for p in records]
    common = [i for i,s in enumerate(fixed) if min(cells(s)) >= 0]
    forward = [i for i,s in enumerate(fixed) if s == F]
    assert set(forward) <= set(common) and (len(common),len(forward),fixed.count(R)) == (149,55,0)
    return dict(requests=N, pairs=BLOCKS, common=common, switches=forward,
                misses=[i for i,p in enumerate(records) if p["slot"]!=p["annotated"]],
                historical_sha256=sha256(json.dumps(records,sort_keys=True,
                    separators=(",",":")).encode()).hexdigest())


def signature(s):
    if s == F:
        return LABELS[0]
    if s == R:
        return LABELS[1]
    a,b = cells(s)
    if min(a,b)>=0:
        return LABELS[2]
    return LABELS[3 if b>=0 else 4 if a>=0 else 5]


def score_pair(a,b):
    """W, common contribution S and full H change, in units of one request."""
    h = (0,-1,1,0,0)
    delta = h[b]-h[a]
    return (2*int((a,b)==(1,2))-2*int((a,b)==(2,1)),
            delta if min(a,b)>=0 else 0, delta)


def units(s):
    return score_pair(*cells(s))


def masks(q,p,shared):
    """Endpoint logical calls. A native diagonal is the same at both onsets."""
    order = [0,1,2,3,0,5,6,3] if shared else list(range(8))
    if shared:
        for i in (0,3):
            assert q[i]==p[i] and q[i+4]==p[i+4]
    letters = q[:4]+p[:4]
    flags = q[4:]+p[4:]
    assert len(letters)==len(flags)==8 and set(flags+letters)<={"0","1"}
    indices = sorted({order[j] for j,v in enumerate(flags) if v=="1"})
    for alternative in product("01",repeat=len(indices)):
        assignments = dict(zip(indices,alternative,strict=True))
        yield "".join(assignments.get(i,letters[i]) for i in order)


@lru_cache(maxsize=8192)
def endpoints(q,p,shared):
    return frozenset(cells(s) for s in masks(q,p,shared))


@lru_cache(maxsize=8192)
def sharp(q,p,native):
    """Recompute both gain memberships and the paired contrasts for every feasible completion."""
    def project(row,j):
        assert len(row)==16
        return row[j:j+4]+row[8+j:12+j]
    lo = endpoints(project(q,0),project(p,0),native)
    hi = endpoints(project(q,4),project(p,4),True)
    outcomes = set()
    for (a,c),(b,d) in product(lo,hi):
        v,w = score_pair(a,b),score_pair(c,d)
        outcomes.add(tuple(x-y for x,y in zip(v,w,strict=True)))
    return tuple((min(c),max(c)) for c in zip(*outcomes,strict=True))


def contrast(z):
    """Q minus P on R, then (Q minus P on R) minus (Q minus P on X)."""
    u = [units(s[:8]) for s in z]
    x = [a-b for a,b in zip(u[0],u[1],strict=True)]
    return x+[x[0]-u[2][0]+u[3][0]]


def bounds(z,native):
    original = sharp(z[0],z[1],native)
    copy = sharp(z[2],z[3],native)[0]
    interaction = (original[0][0]-copy[1],original[0][1]-copy[0])
    out = [*original,interaction]
    for (a,b),v in zip(out,contrast(z),strict=True):
        assert a<=v<=b and (a==v==b or any("1" in t[8:] for t in z))
    return out
