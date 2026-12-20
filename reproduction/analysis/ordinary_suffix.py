"""Paired effects and joint grade sensitivity on the ordinary photo cache.

All policies and eligibility are read from a single execution. The output
contains no prompts, identifiers, references, or text generations.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import gzip
import json
from .matched_s import Row
from .split_weights import rows as physical, unique
from .policy_pairs import TAGS, SIZES, mass_band

ARMS = ("B", "D", "Z", "Hard", "101", "X", "O", "U")
B, D, Z, H, R, X, O, U = range(8)
I = ((4, 14, 5, 16, 15, 6, 8, 7), (4, 12, 3, 10, 11, 2, 0, 1))
PAIRS = ((D, O), (Z, U), (U, O), (Z, D))
MAJORITY = (D, U, Z, R, X)
EXTRA = ((Z, R), (X, Z), (X, R), (D, R), (D, U))
PANELS = TAGS[1:]


def read(data):
    src = json.loads(gzip.decompress((data/"ordinary_suffix/oseval7.json.gz").read_bytes()),
                     object_pairs_hook=unique)
    assert set(src) == {"name", "panel", "blocks", "exchange", "examples"}
    assert type(src["blocks"]) is int and type(src["examples"]) is list
    assert (src["name"], src["panel"], src["blocks"], src["exchange"]) == ("oseval7", "menu", 693, "dev")
    return src["examples"]


def rows(items):
    # This validator checks the full schedule, preview choice, votes and
    # duplicates. Its projected cells 2 and 7 occur in the opposite order.
    for v, r in zip(physical(items), items, strict=True):
        p = r["primary"]
        ix = I[r["slot"]]
        y = tuple(p["score"][j] for j in ix)
        flags = tuple(p["cap"][j] | p["tie"][j] for j in ix)
        perm = (0, 1, 7, 3, 4, 5, 6, 2)
        assert tuple(v.y[i] for i in perm) == y and tuple(v.flags[i] for i in perm) == flags
        yield Row(v.tag, v.pair, v.error, y, flags)


def name(pair):
    a, b = pair
    return ARMS[a]+"-"+ARMS[b]


def terms(y):
    e = y[H]*(1-y[O])
    assert not e*(1-y[B])*y[O]
    path = {name(pair): y[pair[0]]-y[pair[1]] for pair in PAIRS}
    cross = y[Z]-y[D]-y[U]+y[O]
    assert cross == path["Z-U"]-path["D-O"] == path["Z-D"]-path["U-O"]
    assert y[Z]-y[O] == path["D-O"]+path["Z-D"] == path["U-O"]+path["Z-U"]
    path["interaction"] = cross
    out = {k+"."+scope: mask*v for scope, mask in (("all", 1), ("E", e)) for k, v in path.items()}
    out.update({"majority."+ARMS[i]: e*(2*y[i]-1) for i in MAJORITY})
    out.update({name(pair)+".E": e*(y[pair[0]]-y[pair[1]]) for pair in EXTRA})
    assert len(out) == 20
    return out


@lru_cache(None)
def envelope(y, flags):
    free = [(0, 1) if f else (v,) for v, f in zip(y, flags, strict=True)]
    all_terms = [terms(z) for z in product(*free)]
    return {k: (min(x[k] for x in all_terms), max(x[k] for x in all_terms)) for k in all_terms[0]}


def flow(rowset, a, b):
    c = Counter((r.y[a], r.y[b]) for r in rowset)
    n, g, l, both = (c[x] for x in ((0, 0), (1, 0), (0, 1), (1, 1)))
    assert n+g+l+both == len(rowset)
    return dict(gain=g, loss=l, both=both, neither=n, net=g-l)


def report(rr):
    e = [r for r in rr if r.y[H] and not r.y[O]]
    old = [r for r in rr if r.y[O] and not r.y[B]]
    def count(rs):
        return {s: sum(r.y[i] for r in rs) for i, s in enumerate(ARMS)}
    def patterns(rs, indices):
        h = Counter("".join(str(r.y[i]) for i in indices) for r in rs)
        return {"".join(key): h["".join(key)] for key in product("01", repeat=len(indices))}
    ans = {}
    for subset, rs in (("all", rr), ("E", e)):
        matrices = {name(p): flow(rs, *p) for p in PAIRS+EXTRA+((Z,O), (H,O), (O,B), (D,Z), (Z,X))}
        ans[subset] = dict(n=len(rs), hits=count(rs), effects=matrices,
                           flags={s:sum(r.flags[i] for r in rs) for i,s in enumerate(ARMS)},
                           preview_errors=sum(r.error for r in rs))
    ans["E"]["D-U-101-Z"] = patterns(e, (D,U,R,Z))
    ans["E"]["D-U-Z-X"] = patterns(e, (D,U,Z,X))
    ans["E"]["101-Z-X"] = patterns(e, (R,Z,X))
    ans["old"] = dict(n=len(old), hits=count(old))
    return ans


def family(rr, main):
    hist = defaultdict(lambda: {t: Counter() for t in PANELS})
    lo, hi = Counter(), Counter()
    for r in rr:
        bounds = envelope(r.y, r.flags)
        for k, v in terms(r.y).items():
            lower, upper = bounds[k]
            assert lower <= v <= upper
            hist[k][r.tag][r.pair] += v
            lo[k] += lower
            hi[k] += upper
    assert len(hist) == 20
    result = {}
    for k, panels in hist.items():
        assert all(set(panels[t]) == set(range(SIZES[t][0])) for t in PANELS)
        hs = [Counter(panels[t].values()) for t in PANELS]
        assert [sum(h.values()) for h in hs] == [157, 226, 174]
        total = sum(sum(h.values()) for h in panels.values())
        kind, scope = k.split(".")
        if kind == "majority":
            target = 2*main["E"]["hits"][scope]-main["E"]["n"]
        elif kind == "interaction":
            target = main[scope]["effects"]["Z-D"]["net"]-main[scope]["effects"]["U-O"]["net"]
        else:
            target = main[scope]["effects"][kind]["net"]
        assert total == target
        result[k] = mass_band(hs, dict(net=total, low=lo[k], high=hi[k]), 20*len(hist))
    return result


def analyze(src):
    records = list(rows(read(src)))
    main = [r for r in records if r.tag in PANELS]
    assert len(records) == 4220 and len(main) == 3132 and len(set((r.tag, r.pair) for r in main)) == 557
    overall = report(main)
    return dict(arms=ARMS, full=report(records), evaluation=overall, tests=family(main, overall),
                panels={tag:report([r for r in records if r.tag == tag]) for tag in TAGS})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1]/"data")
    print(json.dumps(analyze(parser.parse_args().data), indent=2, sort_keys=True))
