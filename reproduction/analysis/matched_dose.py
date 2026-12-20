"""Matched image odds and expected first-layer attention shifts for photo pairs.

The worker records both orientations. Use only the one chosen by the preview.
TV is in 1e-12 units. Each mixture selects one *entire* reading. Its
probabilities depend only on the prompt measurements, never on a grade.
"""
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np

W = 1 << 24
UNIT = 10**12
SEED, N, RANK, CHUNK = 26122061, 120000, 119626, 1000
ARMS = ("O", "Hard", "D", "U", "S4", "U4", "S36", "U36", "D*", "U*")
O, H, D, U, S4, U4, S36, U36, DS, US = range(10)
IDX = ((8,16,14,7,5,6,13,15), (0,10,12,1,3,2,4,11))
PANEL = (("familiar",136,8), ("single",157,4), ("two",226,8), ("U",174,4))
COMPARE = ((DS,US), (S4,U4), (S36,U36), (D,U4), (D,U36))
MAJ = (DS, US, S4, U4, S36, U36)
KEYS = tuple(f"{ARMS[i]}-{ARMS[j]}.{subset}" for i,j in COMPARE for subset in ("all","E")) + tuple(
    "majority."+ARMS[i] for i in MAJ)
assert len(set(KEYS)) == 16
assert RANK == math.ceil(Fraction((N+1)*319,320))


def unique(values):
    obj = dict(values)
    if len(obj) != len(values):
        raise ValueError("duplicate field")
    return obj


def read(root):
    data = Path(root)/"matched_dose"/"dseval7.json.gz"
    doc = json.loads(gzip.decompress(data.read_bytes()), object_pairs_hook=unique)
    assert set(doc) == {"name","panel","blocks","exchange","examples"}
    assert (doc["name"], doc["panel"], doc["blocks"], doc["exchange"]) == ("dseval7","menu",693,"dev")
    assert type(doc["blocks"]) is int and type(doc["examples"]) is list
    return doc["examples"]


def ratio(num, den):
    """Nearest-even rounding without a floating-point tie comparison."""
    assert type(num) is type(den) is int and 0 <= num <= den and den > 0
    whole, part = divmod(num * W, den)
    return whole + int(2*part > den or (2*part == den and whole % 2 == 1))


class Mix(NamedTuple):
    target: int
    down: int
    boost: tuple
    bracket: str
    residuals: tuple


def match(dose):
    """Return exact conditional mixing weights in units of 1/W."""
    assert len(dose) == 6 and all(type(x) is int and 0 <= x <= UNIT for x in dose)
    d,u,s4,u4,s36,u36 = dose
    assert u <= u4 <= u36 and s4 <= s36 <= d
    target = min(d, u36)
    knots = (0, u, u4, u36)
    labels = ("O","U","U4","U36")
    if target == 0:
        return Mix(0, 0, (W,0,0,0), "zero", (0,0,0))
    down = ratio(target, d)
    hi = next(i for i,x in enumerate(knots) if x >= target)
    lo = hi-1
    assert knots[lo] < target <= knots[hi]
    up = ratio(target-knots[lo], knots[hi]-knots[lo])
    boost = [0]*4
    boost[lo], boost[hi] = W-up, up
    bracket = labels[lo]+":"+labels[hi]
    assert sum(boost) == W and min(boost) >= 0
    a = d*down
    b = sum(k*p for k,p in zip(knots, boost, strict=True))
    errors = (abs(a-target*W), abs(b-target*W), abs(a-b))
    assert max(errors)*10**7 <= UNIT*W
    return Mix(target, down, tuple(boost), bracket, errors)


class Row(NamedTuple):
    panel: str
    group: int
    miss: int
    dose: tuple
    mix: Mix
    y: tuple
    ties: tuple
    caps: tuple

    @property
    def error_fixed(self):
        return (1-self.y[O])*self.y[H]

    @property
    def flags(self):
        return tuple(x | y for x,y in zip(self.ties,self.caps,strict=True))


def measurement(x):
    count = x["queries"]
    assert type(count) is int and 0 < count <= 112
    assert re.fullmatch("[a-f0-9]{64}", x["patch"])
    assert len(x["verify"]) == 3
    for (v,j),m,lim in zip(x["verify"], (3,3,6), (1e-4,5e-5,5e-5), strict=True):
        assert type(v) is float and type(j) is int and 0 <= j < count*56*m and 0 <= v < lim
    assert len(x["dose"]) == 2
    for dose in x["dose"]:
        match(dose)
        assert dose[1] <= math.ceil(UNIT*(math.sqrt(8/7)-1)/(math.sqrt(8/7)+1))


def grades(x, order):
    p = x["primary"]
    assert set(p) == {"score","votes","length","cap","first","tie"}
    for key, seq in p.items():
        assert type(seq) is list and len(seq) == 18 and all(type(t) is int for t in seq)
        assert seq[0] == seq[9] and seq[8] == seq[17]
        if key in ("score","cap","first","tie"):
            assert set(seq) <= {0,1}
    consensus = x["consensus"]
    assert 5 <= x["minimum"] <= consensus <= 10
    for i in range(18):
        assert p["votes"][i] == consensus if p["score"][i] else 0 <= p["votes"][i] <= 10-consensus
        length = p["length"][i]
        assert 1 <= length <= 24 and (not p["cap"][i] or length == 24)
        assert p["first"][i] <= p["tie"][i] and (length > 1 or p["first"][i] == p["tie"][i])
    return tuple(tuple(p[k][i] for i in order) for k in ("score","tie","cap"))


def rows(items):
    fields = {"group","display","iteration","slot","swapped","annotated","consensus","minimum"}
    other = {"preview","primary","dose","verify","patch","queries"}
    assert len(items) == 4220
    off = g = 0
    for name, n, size in PANEL:
        swaps = 0
        for _ in range(n):
            block = items[off:off+size]
            initial = block[0]["annotated"]
            flip = block[0]["swapped"]
            assert initial in (0,1) and flip in (0,1)
            votes = block[0]["consensus"], block[1]["consensus"]
            swaps += flip
            for j, x in enumerate(block):
                assert set(x) == fields | other and all(type(x[k]) is int for k in fields)
                display, step = divmod(j, size//2)
                assert (x["group"],x["display"],x["iteration"],x["swapped"]) == (g,display,step,flip)
                assert x["preview"] == block[j^1]["preview"] and len(x["preview"]) == 2
                assert all(type(s) in (float,int) and math.isfinite(s) for s in x["preview"])
                a,b = x["preview"]
                slot = int(b < a if step%2 else b > a)
                assert slot == x["slot"]
                measurement(x)
                dose = tuple(x["dose"][slot])
                mix = match(dose)
                target = (step//2) ^ (step%2)
                assert x["annotated"] == initial ^ display ^ target
                assert (x["minimum"], x["consensus"]) == (min(votes), votes[target])
                yield Row(name,g,int(slot!=x["annotated"]),dose,mix,*grades(x,IDX[slot]))
            g += 1
            off += size
        assert swaps == n//2
    assert (g,off) == (693,4220)


def values(y, mix):
    ds = (W-mix.down)*y[O] + mix.down*y[D]
    us = sum(w*y[j] for w,j in zip(mix.boost,(O,U,U4,U36),strict=True))
    return tuple(W*t for t in y) + (ds,us)


def terms(y, mix):
    s = values(y, mix)
    e = (1-y[O])*y[H]
    scores = tuple(c*(s[i]-s[j]) for i,j in COMPARE for c in (1,e))
    return scores + tuple(e*(2*s[i]-W) for i in MAJ)


def envelope(row):
    free = [(0,1) if f else (v,) for v,f in zip(row.y,row.flags,strict=True)]
    all_values = [terms(t,row.mix) for t in product(*free)]
    return tuple((min(s),max(s)) for s in zip(*all_values,strict=True))

def summary(x):
    """Linear empirical quartiles. Denominators in the metadata give TV units."""
    assert x
    s = sorted(x)
    def q(i):
        k, m = divmod((len(x)-1)*i,4)
        return (4-m)*s[k] + (m*s[k+1] if m else 0)
    return dict(total=sum(x), min=s[0], max=s[-1], quartiles_x4=[q(i) for i in (1,2,3)])


def shifts(rr):
    if not rr:
        return None
    mixes = [r.mix for r in rr]
    down = sum(m.down for m in mixes)
    boost = [sum(m.boost[i] for m in mixes) for i in range(4)]
    den = len(rr)*W
    assert sum(boost) == den and 0 <= down <= den
    hist = Counter(m.bracket for m in mixes)
    assert set(hist) <= {"zero","O:U","U:U4","U4:U36"}
    tv = {ARMS[j+2]:summary([r.dose[j] for r in rr]) for j in range(6)}
    tv["target"] = summary([m.target for m in mixes])
    down_tv = sum(r.dose[0]*r.mix.down for r in rr)
    up_tv = sum(sum(x*y for x,y in zip((0,*r.dose[1::2]),r.mix.boost,strict=True)) for r in rr)
    return dict(tv=tv, zero=hist["zero"], brackets=dict(sorted(hist.items())),
                clipped_D=sum(r.dose[0]>r.dose[5] for r in rr),
                diluted_D=sum(m.down<W for m in mixes),
                partial_D=sum(0<m.down<W for m in mixes),
                exact_boost_knot=sum(r.mix.target>0 and r.mix.target in r.dose[1::2] for r in rr),
                deterministic_boost=sum(W in m.boost for m in mixes),
                D_weights=[den-down,down], U_weights=boost, weight_den=den,
                weighted_sums=[down_tv,up_tv],
                max_abs_errors=[max(m.residuals[k] for m in mixes) for k in range(3)])


def describe(rr):
    fixed = [r for r in rr if r.error_fixed]
    t = len(fixed)*W
    data = {}
    for j,k in enumerate(ARMS):
        scores = [values(r.y,r.mix)[j] for r in rr]
        gain = sum(s for r,s in zip(rr,scores,strict=True) if not r.y[O])
        loss = sum(W-s for r,s in zip(rr,scores,strict=True) if r.y[O])
        shared = sum(s for r,s in zip(rr,scores,strict=True) if r.error_fixed)
        assert sum(scores) == W*sum(r.y[O] for r in rr)+gain-loss
        assert 0 <= shared <= min(t,gain)
        data[k] = dict(hits=sum(scores), gain=gain, loss=loss, net=gain-loss, shared=shared,
                       forward=[shared,t] if t else None, reverse=[shared,gain] if gain else None,
                       **{field:sum(values(getattr(r,field),r.mix)[j] for r in rr)
                          for field in ("ties","caps","flags")})
    assert data["Hard"]["gain"] == t and data["Hard"]["shared"] == t
    assert not any(data["O"][k] for k in ("gain","loss","shared"))
    return dict(n=len(rr),pairs=len({r.group for r in rr}),misses=sum(r.miss for r in rr),
                E=len(fixed), E_misses=sum(r.miss for r in fixed), readings=data,
                all_shifts=shifts(rr), E_shifts=shifts(fixed),
                any_flags=sum(int(any(r.flags)) for r in rr),
                E_flags=sum(int(any(r.flags)) for r in fixed),
                contrast_units=[sum(terms(r.y,r.mix)[j] for r in rr) for j in range(16)])


def matrices(records):
    """Rows are whole pairs, including those with no signed contribution."""
    out = []
    lo = [0]*16
    hi = [0]*16
    for name,n,size in PANEL[1:]:
        rr = [r for r in records if r.panel == name]
        groups = sorted({r.group for r in rr})
        assert len(groups) == n and [r.group for r in rr] == [g for g in groups for _ in range(size)]
        matrix = np.zeros((n,16),dtype=np.int64)
        for i,r in enumerate(rr):
            row = terms(r.y,r.mix)
            matrix[i//size] += row
            for j,(a,b) in enumerate(envelope(r)):
                assert -W <= a <= row[j] <= b <= W
                lo[j] += a
                hi[j] += b
        out.append(matrix)
    return out, lo, hi


def replicate(arrays):
    """Paired resampling. Reuse the same draws across all sixteen coordinates."""
    assert [a.shape for a in arrays] == [(157,16),(226,16),(174,16)]
    rng = np.random.Generator(np.random.PCG64(SEED))
    original = sum(a.sum(axis=0) for a in arrays)
    ans = np.empty((N,16), dtype=np.int64)
    for start in range(0, N, CHUNK):
        draw = ans[start:start+CHUNK]
        draw[:] = -original
        for a in arrays:
            n = a.shape[0]
            indices = rng.integers(0,n,size=(CHUNK,n),dtype=np.int64)
            draw += a[indices].sum(axis=1)
    assert np.abs(ans).max() <= 2*3132*W
    return original, np.abs(ans)


def inference(rr):
    matrices_by_panel, lo, hi = matrices(rr)
    total, deviations = replicate(matrices_by_panel)
    values_by_rank = np.sort(deviations,axis=0)
    records = {}
    for j,key in enumerate(KEYS):
        point = int(total[j])
        near = [int(values_by_rank[RANK-1+k,j]) for k in (-40,0,40)]
        radius = near[1]
        left,right = point-radius,point+radius
        status = "positive" if min(left,lo[j])>0 else "negative" if max(right,hi[j])<0 else "open"
        assert lo[j] <= point <= hi[j]
        below = int(np.count_nonzero(deviations[:,j] < radius))
        through = int(np.count_nonzero(deviations[:,j] <= radius))
        assert below < RANK <= through
        records[key] = dict(point=point, radius=radius, band=[left,right], grades=[lo[j],hi[j]],
                            status=status, near=near, below=below, through=through,
                            deviations_sha256=sha256(deviations[:,j].astype("<i8").tobytes()).hexdigest())
    return records


def evaluate(items):
    all_rows = list(rows(items))
    rr = [r for r in all_rows if r.panel != "familiar"]
    assert len(rr) == 3132 and len({r.group for r in rr}) == 557
    panels = {tag:describe([r for r in all_rows if r.panel==tag]) for tag,_,_ in PANEL}
    panels["evaluation"] = describe(rr)
    results = inference(rr)
    assert [results[key]["point"] for key in KEYS] == panels["evaluation"]["contrast_units"]
    return dict(arms=list(ARMS), names=list(KEYS), unit=W, tv_unit=UNIT,
                seed=SEED, draws=N, chunk=CHUNK, rank=RANK, panels=panels, tests=results)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(evaluate(read(args.data)),sort_keys=True,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
