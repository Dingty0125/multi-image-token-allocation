"""Protect the corrections of a deployed reader over B.

This is a retrospective decision exercise on the eight measured photo policies.
All prices affect scoring only. There are no new calls to the model.
"""
from collections import Counter
from fractions import Fraction as F
from math import prod
from pathlib import Path
import json

from .hard_photo import ARMS, B, H, O, X, TAGS, SIZES, rows, read
from .photo_pool import law

DATA = Path(__file__).resolve().parents[1]/"data"
PANELS = TAGS[1:]
LABELS = tuple({"000":"B", "111":"O"}.get(k,k) for k in ARMS)
SIZES_BY_PANEL = tuple(SIZES[tag][0] for tag in PANELS)
TOTAL = prod(n**n for n in SIZES_BY_PANEL)


def threshold(lines):
    """Least price >=1 where every challenger is weakly behind R.

    For each challenger give (hit difference, lost protected corrections).
    Return None when some challenger with more hits loses no protected credit.
    """
    assert lines and all(loss >= 0 for diff, loss in lines)
    if any(diff > 0 and loss == 0 for diff, loss in lines):
        return None
    return 1 + max([F(0)] + [F(diff, loss) for diff, loss in lines if loss])


def extreme(y, flags, ref, direction):
    """A single regrading maximizing (+1) or minimizing (-1) every challenger."""
    assert len(y) == len(flags) and set(y) | set(flags) <= {0,1}
    assert 0 <= ref < len(y) and ref != B and direction in (-1,0,1)
    return tuple(int((j != ref) == (direction == 1)) if f and direction else v
                 for j,(v,f) in enumerate(zip(y, flags, strict=True)))


def line(y, ref, other):
    """The challenger minus the reference is D - (price - 1) L."""
    return y[other]-y[ref], (1-y[B])*y[ref]*(1-y[other])


def envelope(grades, ref):
    records = len(grades)
    wins = sum((1-y[B])*y[ref] for y in grades)
    hits = sum(y[ref] for y in grades)
    arms = {}
    for j,name in enumerate(LABELS):
        d, l = map(sum,zip(*(line(y,ref,j) for y in grades),strict=True))
        assert 0 <= l <= wins and 0 <= d+hits <= records
        assert wins-l == sum((1-y[B])*y[ref]*y[j] for y in grades)
        arms[name] = dict(hits=d+hits, kept=wins-l, D=d, L=l)
    t = threshold([(v["D"],v["L"]) for v in arms.values()])
    ties = [name for name,v in arms.items() if name != LABELS[ref] and t is not None
            and v["D"] == (t-1)*v["L"]]
    return dict(hits=hits, corrections=wins, arms=arms, ties=ties,
                threshold=str(t) if t is not None else None)


def lower_bound(failures, total):
    assert total > 0 and all(0 <= v <= total for v in failures)
    return F(max(0, total-sum(failures)), total)


def margin(panel, grades, ref, other, price, orientation):
    """Orientation +1 tests a challenger against R. -1 tests R against it."""
    assert price >= 1 and type(price) is int and orientation in (-1,1)
    clustered = {tag:[0]*n for tag,n in zip(PANELS,SIZES_BY_PANEL,strict=True)}
    for item,y in zip(panel,grades,strict=True):
        d,l = line(y, ref, other)
        clustered[item.tag][item.pair] += orientation*(d-(price-1)*l)
    hist = [Counter(clustered[tag]) for tag in PANELS]
    center = sum(map(sum,clustered.values()))
    mass = law(hist)
    assert sum(mass.values()) == TOTAL
    assert sum(v*n for v,n in mass.items()) == TOTAL*center
    var = sum(sum(x*x*n for x,n in h.items()) -
              F(sum(x*n for x,n in h.items())**2, sum(h.values())) for h in hist)
    assert sum((x-center)**2*n for x,n in mass.items()) == TOTAL*var
    bad = sum(n for x,n in mass.items() if x <= 0)
    return dict(net=center, nonpositive=bad,
                histograms=[sorted([k,n] for k,n in h.items()) for h in hist])


def analyze(root=DATA):
    if not __debug__:
        raise RuntimeError("enable assertions")
    panel = [r for r in rows(read(root)) if r.tag in PANELS]
    pairs = Counter((r.tag,r.pair) for r in panel)
    assert SIZES_BY_PANEL == (157,226,174)
    assert pairs == Counter({(k,i):SIZES[k][1] for k in PANELS for i in range(SIZES[k][0])})
    assert len(panel) == 3132 and sum(r.error for r in panel) == 108
    prices, tests = {}, {}
    for ref in (O,X):
        adv = {}
        for j, key in ((-1,"lower"),(0,"recorded"),(1,"upper")):
            g = [extreme(r.y, r.flags, ref, j) for r in panel]
            adv[key] = envelope(g,ref)
        prices[LABELS[ref]] = adv
        # Hard-O is weakest at 5. All seven X advantages are weakest at 4.
        orientation, price = (1,5) if ref == O else (-1,4)
        for other in ([H] if ref == O else [i for i in range(len(ARMS)) if i != X]):
            t = margin(panel,[r.y for r in panel],ref,other,price,orientation)
            def diff(bound):
                a = adv[bound]["arms"][LABELS[other]]
                return orientation*(a["D"]-(price-1)*a["L"])
            assert t["net"] == diff("recorded")
            t["worst"] = min(diff("lower"),diff("upper"))
            t["best"] = max(diff("lower"),diff("upper"))
            assert t["worst"] <= t["net"] <= t["best"]
            left,right = (other,ref) if orientation == 1 else (ref,other)
            tests[LABELS[left]+"-"+LABELS[right]] = dict(price=price, **t)
    assert len(tests) == 8
    bad = [v["nonpositive"] for v in tests.values()]
    joint = lower_bound(bad,TOTAL)
    return dict(records=len(panel), pairs=len(pairs), prices=prices, tests=tests,
                total=TOTAL, bad_sum=sum(bad), lower=str(joint))


if __name__ == "__main__":
    print(json.dumps(analyze(),indent=2))
