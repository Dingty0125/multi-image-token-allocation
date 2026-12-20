"""What fraction of a change in retained sites can eleven suffix choices recover?

Read only the two new anonymous exports for scores. The previous runs identify
the same requests and supply consistency checks. Each score is a rational
number until the results are formatted. The oracle only bounds this menu.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json

import numpy as np

from . import hard_page as hp
from .neutral_precision import counts, exact
from .site_credit import distribution

DRAWS, ORDER, SEED = 120000, 119501, 26122054
QUOTAS = (0, 12, 24, 48, 96, 192, 288, 336, 360, 372, 384)
NAMES = tuple(map(str, QUOTAS)) + ("Any",)
H, O = 0, 1 + QUOTAS.index(336)
# New row index, with Hard first, then increasing quota. The selection is
# independent of both the answer and the evidence-page annotation.
LAYOUT = ((16, 7, 13, 14, 15, 6, 7, 13, 8, 14, 15, 5),
          (10, 2, 4, 11, 12, 1, 2, 4, 0, 11, 12, 3))
FILE = (0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
COMMON = (0, 1, 3, 5, 6, 8, 9, 10, 16, 17)
EARLIER = (0, 3, 5, 8, 9, 10, 16, 17)
METRICS = ("O", "Hard", "level", "G", "hard_loss", "gain", "loss", "J", "C", "low", "high")


def grid(root, name, tags):
    data = hp.load(root, "quota_page", name)
    assert set(data) == {"name", "groups", "examples"}
    rows = data["examples"]
    assert [tuple(r[k] for k in hp.FIELDS) for r in rows] == tags
    assert all(set(r) == set(hp.FIELDS + hp.MARKS) for r in rows)
    by_input = {}
    for r in rows:
        assert all(type(r[k]) is int for k in hp.FIELDS)
        for key in hp.MARKS:
            values = r[key]
            assert type(values) is list and len(values) == 18
            assert values[0] == values[9] and values[8] == values[17]
            if key == "score":
                assert all(type(x) in (float, int) and (x == 0 or .5 <= x <= 1) for x in values)
                assert all((exact(x) == 1) == (x == 1) for x in values)
            else:
                lo, hi = (1, 32) if key == "length" else (0, 1)
                assert all(type(x) is int and lo <= x <= hi for x in values)
        physical = tuple(r[k] for k in hp.MARKS if k not in hp.GRADES)
        assert physical == by_input.setdefault(r["input_group"], physical)
    z = {k: np.asarray([r[k] for r in rows]) for k in hp.MARKS}
    assert np.array_equal(z["score"] == 1, z["exact"])
    assert (z["first"] <= z["tie"]).all()
    assert ((z["length"] > 1) | (z["first"] == z["tie"])).all()
    assert ((z["cap"] == 0) | (z["length"] == 32)).all()
    return z


def join(a, b, slots):
    """Reject even one inconsistent shared grade or mark, on either layout."""
    assert set(a) == set(b) == set(hp.MARKS)
    assert all(x.shape == (len(slots), 18) for z in (a, b) for x in z.values())
    assert all(type(s) is int and s in (0, 1) for s in slots)
    rows = np.asarray(LAYOUT)[slots]
    files = np.asarray(FILE)[None, :]
    chosen = {}
    for k in hp.MARKS:
        assert np.array_equal(a[k][:, COMMON], b[k][:, COMMON]), k
        chosen[k] = np.stack([a[k], b[k]])[files, np.arange(len(slots))[:, None], rows]
    return chosen


def observed(root):
    slots = hp.preview.replay(root / "preview.json.gz")
    tags, old, unique, info = hp.read(root, "hpeval7", slots)
    a, b = [grid(root, name, tags) for name in ("qaeval7", "qbeval7")]
    selected = join(a, b, slots)
    earlier = {k: int((old[k][:, EARLIER] != a[k][:, EARLIER]).sum()) for k in hp.MARKS}
    assert 2 * 18 * info["inputs"] == 29916 and info["inputs"] * len(FILE) == 9972
    assert len(slots) * len(FILE) == 10008
    return tags, selected, unique, dict(membership=info, history_differences=earlier)


def movement(o, h, x):
    g = max(0, h - o)
    j = max(0, min(x, h) - o)
    return (o, h, x, g, max(0, o - h), max(0, x - o), max(0, o - x), j, 2 * j - g)


def limits(o, h, fo, fh, bounds):
    """Exact per-record endpoints of C. None denotes the O alias.

    C increases weakly with each candidate grade. In Any, dropping O from
    the maximum leaves J unchanged even as O varies. At either candidate
    endpoint the remaining function is affine on each ordering of o,h,x.
    Vertices tie free grades with a fixed grade or a boundary.
    """
    extremes = []
    for x in (0,) if bounds is None else set(bounds):
        knots = {0, 1, x}
        if not fo:
            knots.add(o)
        if not fh:
            knots.add(h)
        for u, v in product(knots if fo else [o], knots if fh else [h]):
            extremes.append(movement(u, v, u if bounds is None else x)[-1])
    return min(extremes), max(extremes)


def record(y, flags, anchor=O):
    """Hard is first. All other entries, including the anchor, form the menu."""
    assert len(y) == len(flags) >= 3 and 0 < anchor < len(y)
    assert 0 <= min(y) <= max(y) <= 1 and set(flags) <= {False, True}
    o, h = y[anchor], y[H]
    bounds = [(0, 1) if f else (x, x) for x, f in zip(y, flags, strict=True)]
    bounds[anchor] = None
    candidates = [b for b in bounds[1:] if b is not None]
    oracle = tuple(map(max, zip(*candidates, strict=True)))
    output = []
    for x, pair in zip((*y[1:], max(y[1:])), (*bounds[1:], oracle), strict=True):
        point = movement(o, h, x)
        lower, upper = limits(o, h, flags[anchor], flags[0], pair)
        assert lower <= point[-1] <= upper
        output.append((*point, lower, upper))
    assert output[anchor - 1][7] == 0 and output[-1][6] == 0
    assert output[-1][7] == max(r[7] for r in output[:-1])
    return output


def exposures(tags, mode, unique):
    """Nonzero denominator groups depend on the prespecified weighting scheme."""
    groups = [r[0] for r in tags]
    sizes = Counter(groups)
    rows = list(range(len(tags)))
    if mode == "exact":
        return rows, [F(100, len(rows))] * len(rows)
    if mode == "agreement":
        rows = [i for i, r in enumerate(tags) if r[-1] == r[-2]]
        assert len(rows) == 708
    elif mode == "unique":
        rows = [i for i in rows if unique[i]]
        assert len(rows) == 828
        sizes = Counter(groups[i] for i in rows)
    else:
        assert mode == "all"
    u = [F(1, sizes[groups[i]]) for i in rows]
    total = sum(u)
    return rows, [v * 100 / total for v in u]


def summarize(records, tags, mode, unique, draws=None):
    ids, weights = exposures(tags, mode, unique)
    assert sum(weights) == 100
    assert (draws is not None) == (mode == "all")
    rows = {}
    for j, name in enumerate(NAMES):
        cols = list(zip(*(records[i][j] for i in ids), strict=True))
        m = {k: sum(v * w for v, w in zip(col, weights, strict=True))
             for k, col in zip(METRICS, cols, strict=True)}
        assert m["O"] + m["G"] - m["hard_loss"] == m["Hard"]
        assert m["O"] + m["gain"] - m["loss"] == m["level"]
        assert 0 <= m["J"] <= min(m["G"], m["gain"])
        assert m["C"] == 2 * m["J"] - m["G"]
        if m["G"] > 0:
            m["share"] = m["J"] / m["G"]
        if draws is None:
            for field in ("low", "high"):
                del m[field]
        rows[name] = {k: str(v) for k, v in m.items()}
        if draws is None:
            continue
        groups = [F()] * 173
        containing, improved, shared = set(), set(), set()
        for i, w in zip(ids, weights, strict=True):
            group, point = tags[i][0], records[i][j]
            groups[group] += w * 173 * point[8]
            if point[8]:
                containing.add(group)
            if point[3]:
                improved.add(group)
            if point[7]:
                shared.add(group)
        c, r, below, through = distribution(groups, draws, ORDER)
        assert c == m["C"] and m["low"] <= c <= m["high"]
        sign = int(c > r and m["low"] > 0) - int(c < -r and m["high"] < 0)
        rows[name].update(radius=str(r), band=[str(c-r), str(c+r)], sign=sign,
                          below=below, through=through, active=sum(v != 0 for v in groups),
                          has_changes=len(containing), has_gains=len(improved), has_shared=len(shared))
    scores = {k: F(rows[k]["J"]) for k in NAMES[:-1]}
    best = max(scores.values())
    assert best <= F(rows["Any"]["J"]) and F(rows["Any"]["loss"]) == 0
    assert F(rows["336"]["C"]) == -F(rows["Any"]["G"])
    return dict(records=len(ids), components=len({tags[i][0] for i in ids}),
                best=[k for k in scores if scores[k] == best], rows=rows)


def analyze(root=hp.DATA):
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert (ORDER - 1) * 240 < 239 * (DRAWS + 1) <= ORDER * 240 and len(NAMES) * 20 == 240
    tags, z, unique, execution = observed(root)
    flagged = (z["tie"] | z["cap"]).astype(bool)
    scores = [record(list(map(exact, y)), f.tolist())
              for y, f in zip(z["score"], flagged, strict=True)]
    literal = [record(y.tolist(), [False] * len(y)) for y in z["exact"]]
    draws = counts(173, DRAWS, SEED)
    panels = {k: summarize(literal if k == "exact" else scores, tags, k, unique,
                           draws if k == "all" else None)
              for k in ("all", "exact", "agreement", "unique")}
    rows = panels["all"]["rows"]
    fixed = [rows[k]["sign"] for k in NAMES[:-1]]
    decision = 1 if 1 in fixed else -1 if set(fixed) == {-1} else 0
    by_arm = {}
    for j, k in enumerate(("Hard", *NAMES[:-1])):
        incidence = flagged[:, j] | flagged[:, H] | flagged[:, O]
        by_arm[k] = dict(tie=int(z["tie"][:, j].sum()), first=int(z["first"][:, j].sum()),
                         cap=int(z["cap"][:, j].sum()), marked=int(flagged[:, j].sum()),
                         involved=int(incidence.sum()))
    by_arm["Any"] = dict(involved=int(flagged.any(axis=1).sum()))
    return dict(execution=execution, flags=by_arm, panels=panels,
                family=dict(draws=DRAWS, rank=ORDER, seed=SEED, tests=len(NAMES),
                            fixed=decision, any=rows["Any"]["sign"]))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=hp.DATA,
                        help="grade root including preview, grids, hard_page and quota_page")
    print(json.dumps(analyze(parser.parse_args().data), indent=2, allow_nan=False))
