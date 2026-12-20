"""Missed gains under free regrading of tied or capped responses.

This is a retrospective sensitivity analysis on fixed inputs. See MISSED_CREDIT.md.
Python rational arithmetic starts at the binary64 mean computed from the records for each action.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
import argparse
import json
from pathlib import Path

DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"
ZERO, ONE = F(0), F(1)
GRADES = ("ANLS", "exact", "literal", "exact_literal")
CONDITIONS = ("recorded", "first_or_cap", "tie_or_cap")


def box(scores, free, baseline=4, fetch=19, count=18):
    """Project the individual action intervals to O, B and the best other reuse."""
    assert len(scores) == len(free) and 0 <= baseline < count <= fetch < len(scores)
    assert count > 1 and all(ZERO <= s <= ONE for s in scores)
    pairs = [(ZERO, ONE) if flag else (s, s) for s, flag in zip(scores, free, strict=True)]
    other = [p for i, p in enumerate(pairs[:count]) if i != baseline]
    return (*pairs[fetch], *pairs[baseline], *(max(x) for x in zip(*other, strict=True)))


def credit(o, b, r):
    return max(o - b, ZERO), max(o - max(b, r), ZERO)


@lru_cache(maxsize=8192)
def vertices(bounds, upper):
    """For fixed t, L-tG decreases in r. The remaining vertices use interval ends."""
    ol, oh, bl, bh, rl, rh = bounds
    assert ZERO <= ol <= oh <= ONE and ZERO <= bl <= bh <= ONE and ZERO <= rl <= rh <= ONE
    r = rl if upper else rh
    # Endpoints outside the interval cannot be coordinates of a vertex.
    os = sorted(x for x in set(bounds) if ol <= x <= oh)
    bs = sorted(x for x in set(bounds) if bl <= x <= bh)
    return tuple((*credit(o, b, r), DIGITS[6*bounds.index(o) + bounds.index(b)])
                 for o, b in product(os, bs))


def optimize(groups, t, upper):
    """Return gross gain, missed gain and one feasible choice for every distinct box."""
    assert ZERO <= t <= ONE
    chooser = max if upper else min
    gross, lost, choices = ZERO, ZERO, {}
    for bounds, w in groups.items():
        g, l, digit = chooser(vertices(bounds, upper), key=lambda item: item[1] - t*item[0])
        assert w > 0 and ZERO <= l <= g
        gross += w*g
        lost += w*l
        choices[bounds] = digit
    return gross, lost, choices


def ratio(groups, boxes, upper):
    """Find and certify a root of the weighted piecewise-linear envelope."""
    t = ZERO
    seen = set()
    while t not in seen:
        seen.add(t)
        g, l, choices = optimize(groups, t, upper)
        assert g > 0
        if l == t*g:
            mass = sum(groups.values())
            return dict(t=str(t), G=str(g/mass), L=str(l/mass),
                        witness="".join(choices[x] for x in boxes))
        t = l/g
    raise ArithmeticError("repeated nonoptimal ratio")


def summarize(boxes, weights):
    if not boxes or len(boxes) != len(weights) or any(w <= 0 for w in weights):
        raise ValueError("expected one strictly positive weight per input")
    groups = Counter()
    for w, v in zip(weights, boxes, strict=True):
        groups[v] += w
    mass = sum(weights)
    lead = best_lead = lost = gross = ZERO
    covered = [ZERO, ZERO]
    strict = full = 0
    for w, (ol, oh, bl, bh, rl, rh) in zip(weights, boxes, strict=True):
        gap = ol - max(bh, rh)
        lead += w*(max(bl, rl) - oh)
        best_lead += w*(max(bh, rh) - ol)
        covered[0] += w*max(min(ol, rl)-bh, ZERO)
        covered[1] += w*max(min(oh, rh)-bl, ZERO)
        lost += w*max(gap, ZERO)
        gross += w*max(ol-bh, ZERO)
        strict += int(gap > 0)
        full += int(gap == 1)
    assert (strict > 0) == (lost > 0) and ZERO <= lost <= gross
    half, share = [], []
    for upper in (False, True):
        g, l, _ = optimize(groups, F(1, 2), upper)
        half.append(str((2*l-g)/mass))
        if gross > 0:
            share.append(ratio(groups, boxes, upper))
    assert len(share) == 0 or ZERO <= F(share[0]['t']) <= F(share[1]['t']) <= ONE
    assert covered[0] <= covered[1] and lead <= best_lead
    return dict(covered=[str(x/mass) for x in covered], lead_max=str(best_lead/mass),
                inputs=len(boxes), forced=strict, full=full, G_min=str(gross/mass),
                L_min=str(lost/mass), lead_min=str(lead/mass),
                joint=bool(lead > 0 and lost > 0), majority=half, share=share or None)


def nested(sequence):
    for small, big in zip(sequence, sequence[1:]):
        assert all(F(big[k]) <= F(small[k]) for k in ("L_min", "lead_min", "G_min"))
        assert all(big[k] <= small[k] for k in ("forced", "full"))
        assert F(big["lead_max"]) >= F(small["lead_max"])
        assert F(big["covered"][0]) <= F(small["covered"][0])
        assert F(big["covered"][1]) >= F(small["covered"][1])
        assert F(big["majority"][0]) <= F(small["majority"][0])
        assert F(big["majority"][1]) >= F(small["majority"][1])
        if big["share"] is not None:
            a, b = (F(r["t"]) for r in small["share"])
            lo, hi = (F(r["t"]) for r in big["share"])
            assert lo <= a <= b <= hi


def audit(root):
    from . import fetch_application as app
    from . import fetch_estimators as estim
    paths = [root / f for f in ("physical.json.gz", "fetch-answers.json.gz")]
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}
    scan, table = app.read(root)
    app.doc.validate(scan)
    assert table["physical"] == app.checksum(scan)
    assert tuple(table["actions"]) == estim.ACTIONS
    assert (estim.B, estim.O, estim.C) == (4, 19, 18)
    assert GRADES == app.old.METRICS and CONDITIONS[1:] == app.old.TAGS
    panels = {}
    for key in app.PANELS:
        entries, _ = app.panel(scan, table, key)
        weights = [e["weight"] for e in entries]
        assert sum(weights) == (F(358794655, 1105104) if key == "long" else 121)
        by_grade = {}
        for index, grade in enumerate(GRADES):
            scores = [[F(float(x)) for x in e["data"][:, index]] for e in entries]
            seq = []
            for j in (-1, 0, 1):
                choices = [box(s, e["flags"][j] if j >= 0 else [False]*21)
                           for s, e in zip(scores, entries, strict=True)]
                seq.append(summarize(choices, weights))
            nested(seq)
            by_grade[grade] = dict(zip(CONDITIONS, seq, strict=True))
        panels[key] = by_grade
    return dict(sha256=hashes, panels=panels)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "transfer")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.data), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            f.write(result + "\n")
    else:
        print(result)
