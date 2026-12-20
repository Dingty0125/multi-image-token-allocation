"""Read the historical nine-row comparisons again with the selection clause removed.

Each display has four original prompts and one bare prompt. Both histories
use the original signed prediction, even for ties and mistakes. Each bare
physical row supplies one answer to all prompts selecting that row. The
reference labels for the two items are mutually exclusive. Sensitivity
triples are [observed, smallest, largest] on fixed original eligibility.
"""
from collections import Counter
from itertools import product
import json

from rerun import onset_history as history

# Name -> start (P=0, Q=1), B/M/C/O column. B and O agree across starts.
ARMS = {"B": (0, 0), "MP": (0, 1), "MQ": (1, 1),
        "CP": (0, 2), "CQ": (1, 2), "O": (0, 3)}
NETS = {"PP": ("MP", "CP"), "QQ": ("MQ", "CQ"), "QP": ("MQ", "CP")}
ZERO = [0, 0, 0]


def plus(a, b):
    return [x+y for x, y in zip(a, b, strict=True)]


def minus(a, b):
    return [a[0]-b[0], a[1]-b[2], a[2]-b[1]]


def nets(table):
    # These comparisons use disjoint sets of control calls.
    out = {name: minus(table[m], table[c]) for name, (m, c) in NETS.items()}
    out["shift"] = minus(out["QQ"], out["PP"])
    return out


def at(row):
    return (row["iteration"]//2) ^ (row["iteration"]%2)


def verify(rows, item):
    assert set(item) == {"group", "display", "whole", "cap", "tie"}
    assert (item["group"], item["display"]) == (rows[0]["group"], rows[0]["display"])
    assert all(type(item[k]) is int for k in ("group", "display"))
    assert [at(x) for x in rows] == [0, 1, 1, 0]
    q = [r["bare"] for r in rows]
    assert q[0] == q[3] and q[1] == q[2]
    p = item["whole"]
    for v in (q[:2], p, item["cap"], item["tie"]):
        assert len(v) == 2
        for bits in v:
            history.require_bits(bits)
    for v in (p, q[:2]):
        assert all(x+y <= 1 for x, y in zip(*v, strict=True))
    for x, y in zip(p, q[:2], strict=True):
        assert x[::4] == y[::4]
    for k in ("cap", "tie"):
        assert item[k][0][::4] == item[k][1][::4]
    assert all([a["slot"], b["slot"]] != [1, 1] for a, b in (rows[:2], rows[2:]))
    return p, q[:2]


def alternatives(rows, item, grades, arm):
    """Yield recorded hits first, then all allowed assignments for one arm."""
    start, column = ARMS[arm]
    keys = [history.BMCO[r["slot"]][column] for r in rows]
    marks = grades[start]
    bits = tuple(marks[at(r)][k] for r, k in zip(rows, keys, strict=True))
    yield bits
    # Same physical answer against two different items can earn at most one label.
    allowed = {}
    for k in sorted(set(keys)):
        if item["cap"][start][k] or item["tie"][start][k]:
            allowed[k] = [(0, 0), (0, 1), (1, 0)]
        else:
            allowed[k] = [(marks[0][k], marks[1][k])]
    for values in product(*allowed.values()):
        score = dict(zip(allowed, values, strict=True))
        yield tuple(score[k][at(r)] for r, k in zip(rows, keys, strict=True))


def triple(series):
    return [series[0], min(series), max(series)]


def doubles(bits):
    return tuple(bits[j]*bits[j+1] for j in (0, 2))


def swap(t):
    return (1-t["MP"])*t["CP"]*t["MQ"]*(1-t["CQ"])


def links(a, b):
    return dict(both=a*b, original=a*(1-b), bare=b*(1-a), neither=(1-a)*(1-b))


def panel(key, root, original, extra):
    grid = history.read(root / "grids" / (key + ".json.gz"))
    scored, caps, ties = history.joined(key, grid, original)
    flags = caps | ties
    truth = scored["default"]
    assert set(extra) == {"grid_sha256", "displays"}
    assert extra["grid_sha256"] == history.digest(grid)
    n = grid["groups"]
    assert len(extra["displays"]) == 2*n
    subsets = ("all", "gains")
    forms = ("original", "bare")
    levels = {u: {w: {a: ZERO for a in ARMS} for w in forms} for u in subsets}
    link = {a: Counter() for a in (*ARMS, "swap")}
    totals = {a: dict(both=ZERO, orders=0, pairs=0, same_cue_both_orders=0) for a in ARMS}
    seen = {a: {} for a in ARMS}
    gains = tied = 0
    for d, item in enumerate(extra["displays"]):
        base = 4*d
        rows = grid["examples"][base:base+4]
        grades = verify(rows, item)
        tied += sum(rows[j]["slot"] == rows[j+1]["slot"] for j in (0, 2))
        record = {a: [] for a in ARMS}
        erased = {}
        take = [int(truth[i, 0, 0] == 0 and truth[i, 0, 3] == 1) for i in range(base, base+4)]
        gains += sum(take)
        for arm, (p, c) in ARMS.items():
            scored_choices = list(alternatives(rows, item, grades, arm))
            erased[arm] = scored_choices[0]
            v = totals[arm]
            v["both"] = plus(v["both"], triple([sum(doubles(b)) for b in scored_choices]))
            seen[arm][d] = set(j for j, hit in enumerate(doubles(erased[arm])) if hit)
            for j in range(4):
                bit = int(truth[base+j, p, c])
                record[arm].append(bit)
                t = [bit, 0, 1] if flags[base+j, p, c] else [bit]*3
                for u in subsets:
                    if u == "all" or take[j]:
                        orig = levels[u]["original"]
                        orig[arm] = plus(orig[arm], t)
            for u in subsets:
                counts = [sum(x for j, x in enumerate(b) if u == "all" or take[j])
                          for b in scored_choices]
                current = levels[u]["bare"]
                current[arm] = plus(current[arm], triple(counts))
        for j in range(4):
            if take[j]:
                x, y = ({a: vals[a][j] for a in ARMS} for vals in (record, erased))
                x["swap"], y["swap"] = swap(x), swap(y)
                for arm in link:
                    link[arm].update(links(x[arm], y[arm]))
    for arm in link:
        assert sum(link[arm].values()) == gains
    assert levels["gains"]["original"]["B"][0] == 0
    assert levels["gains"]["original"]["O"][0] == gains
    for arm, v in totals.items():
        sets = seen[arm]
        v["orders"] = sum(bool(s) for s in sets.values())
        v["pairs"] = sum(bool(sets[d] | sets[d+1]) for d in range(0, 2*n, 2))
        v["same_cue_both_orders"] = sum(bool(sets[d] & sets[d+1]) for d in range(0, 2*n, 2))
        v["excess"] = minus(levels["all"]["bare"][arm], [4*n]*3)
        v["neither"] = v["both"][0] - v["excess"][0]
        v["one"] = 4*n - v["neither"] - v["both"][0]
        assert min(v["neither"], v["one"]) >= 0
        assert v["one"] + 2*v["both"][0] == levels["all"]["bare"][arm][0]
        assert v["both"][2] <= 4*n - tied
    assert totals["B"]["both"] == ZERO and totals["B"]["excess"][2] <= 0
    contrasts = {}
    for u in subsets:
        out = {w: nets(levels[u][w]) for w in forms}
        out["change"] = {k: minus(out["bare"][k], t) for k, t in out["original"].items()}
        contrasts[u] = out
    return dict(groups=n, requests=8*n, gains=gains, cue_orders=4*n, tied=tied,
                levels=levels, contrasts=contrasts, links=link, opposite=totals)


def analyze(root=history.DATA):
    if not __debug__:
        raise RuntimeError("enable assertions")
    original = history.read(root / history.SUPPLEMENT)
    extra = history.read(root / "erasure.json.gz")
    assert extra.keys() == original.keys() == history.REFERENCE.keys()
    return {k: panel(k, root, original[k], extra[k]) for k in extra}


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, sort_keys=True))
