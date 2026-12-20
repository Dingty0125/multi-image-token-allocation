"""Masking, boosting and same-answer coverage on the original two-page prefix.

Read compact anonymous exports. Rebuild the selected physical rows using the
preview alone, retain every reference and verify all common grades and marks.
Compare each element to Hard on the same reference before aggregating.
"""
from fractions import Fraction as F
from itertools import product
import json

import numpy as np

from analysis import hard_page as hp, page_suffix as menu
from analysis.neutral_precision import exact, counts
from analysis.site_credit import distribution

SEED, DRAWS, ORDER = 26122055, 120000, 119251
ARMS = ("Hard", "O", "D", "U", "Z", "96", "360", "372")
INDEX = ((16, 8, 13, 7, 5, 6, 14, 15), (10, 0, 4, 2, 3, 1, 11, 12))
SHARED_A = tuple(i for i in range(18) if i not in (2, 4, 7, 13))
MAJORITY = ("D", "U", "Z", "A11", "A12", "A13")
DIFFERENCE = ("D-U", "D-Z")
TESTS = MAJORITY + DIFFERENCE
STEPS = (("D", "O"), ("U", "O"), ("Z", "U"), ("Z", "D"))
REPORT = ("O", "Hard", "D", "U", "Z", "A11", "A12", "A13")


def fresh(folder, tags):
    doc = hp.load(folder, "decomposed_page", "dceval7")
    assert set(doc) == {"name", "groups", "examples"}
    rows = doc["examples"]
    assert [tuple(r[k] for k in hp.FIELDS) for r in rows] == tags
    for r in rows:
        assert set(r) == set(hp.FIELDS + hp.MARKS)
        assert all(type(r[k]) is int for k in hp.FIELDS)
        for k in hp.MARKS:
            a = r[k]
            assert type(a) is list and len(a) == 18 and a[0] == a[9] and a[8] == a[17]
            if k == "score":
                assert all(type(x) in (int, float) and (x == 0 or .5 <= x <= 1) for x in a)
                assert all((exact(x) == 1) == (x == 1) for x in a)
            else:
                lo, hi = (1, 32) if k == "length" else (0, 1)
                assert all(type(x) is int and lo <= x <= hi for x in a)
    z = {k: np.asarray([r[k] for r in rows]) for k in hp.MARKS}
    assert (z["first"] <= z["tie"]).all()
    assert np.array_equal(z["score"] == 1, z["exact"])
    assert ((z["length"] != 1) | (z["first"] == z["tie"])).all()
    assert ((z["cap"] == 0) | (z["length"] == 32)).all()
    _, ix, inv = np.unique([r[3] for r in tags], return_index=True, return_inverse=True)
    for k in set(hp.MARKS) - set(hp.GRADES):
        assert np.array_equal(z[k], z[k][ix][inv])
    return z


def observed(root, source):
    slots = hp.preview.replay(root / "preview.json.gz")
    tags, prior, unique, info = hp.read(root, "hpeval7", slots)
    new = fresh(source, tags)
    a, b = [menu.grid(root, k, tags) for k in ("qaeval7", "qbeval7")]
    legacy = menu.join(a, b, slots)
    idx = np.asarray(INDEX)[slots]
    selected = {k: np.take_along_axis(new[k], idx, axis=1) for k in hp.MARKS}
    diffs = {}
    for key, other, shared in (("A", a, SHARED_A), ("B", b, menu.COMMON),
                               ("Hard", prior, menu.EARLIER)):
        diffs[key] = {k: int((other[k][:, shared] != new[k][:, shared]).sum()) for k in hp.MARKS}
    assert not any(v for key in ("A", "B") for v in diffs[key].values()), diffs
    # The sole use of the historical grids after linkage is for the older menu.
    for k in hp.MARKS:
        before = legacy[k].copy()
        for j, label in enumerate(ARMS):
            if label not in ("D", "U"):
                code = {"Hard": 0, "O": menu.O, "Z": len(menu.QUOTAS)}
                col = code[label] if label in code else menu.QUOTAS.index(int(label)) + 1
                assert np.array_equal(selected[k][:, j], legacy[k][:, col])
                legacy[k][:, col] = selected[k][:, j]
        assert np.array_equal(legacy[k], before)
        assert np.array_equal(legacy[k][:, 1:].max(1), before[:, 1:].max(1))
    return tags, unique, selected, legacy, dict(membership=info, differences=diffs)


def overlap(o, h, x):
    return max(0, min(x, h) - o)


def gap(o, h, a, b):
    return overlap(o, h, a) - overlap(o, h, b)


def gap_limits(o, h, fo, fh, a, b):
    """Exact range for two *distinct* candidates on one reference.

    a and b contain each candidate's low/high grade. J is nondecreasing
    in its last argument. With those arguments fixed, each linear piece
    has a vertex at a boundary, a fixed grade or equality of free grades.
    """
    out = []
    for x, y, extreme in ((a[0], b[1], min), (a[1], b[0], max)):
        knots = {0, 1, x, y}
        if not fo:
            knots.add(o)
        if not fh:
            knots.add(h)
        out.append(extreme(gap(u, v, x, y) for u, v in product(
            knots if fo else [o], knots if fh else [h])))
    return tuple(out)


def record(arms, flags, older, marks):
    """One contribution to each estimand and the coupled regrading ranges."""
    assert len(older) == len(marks) == 12 and set(arms) == set(flags) == set(ARMS)
    assert older[0] == arms["Hard"] and older[menu.O] == arms["O"]
    assert marks[0] == flags["Hard"] and marks[menu.O] == flags["O"]
    assert older[-1] == arms["Z"] and marks[-1] == flags["Z"]
    o, h = arms["O"], arms["Hard"]
    fo, fh = flags["O"], flags["Hard"]
    v = dict(arms)
    limits = {k: (0, 1) if flags[k] else (w, w) for k, w in arms.items()}
    # O is inside the maximum for a level. In J an O alternative gives
    # zero improvement for every choice of O. Do not vary that alias.
    candidates = [(0, 1) if f else (x, x)
                  for j, (x, f) in enumerate(zip(older, marks, strict=True))
                  if j not in (0, menu.O)]
    assert len(candidates) == 10
    for key, extra in (("A11", None), ("A12", "D"), ("A13", "U")):
        if extra is not None:
            candidates.append(limits[extra])
        limits[key] = tuple(map(max, zip(*candidates, strict=True)))
        v[key] = max(older[1:]) if extra is None else max(v["A11" if extra == "D" else "A12"], arms[extra])
    movements = {k: menu.movement(o, h, v[k]) for k in REPORT}
    j = {k: row[7] for k, row in movements.items()}
    assert j["A11"] >= j["Z"] and j["A12"] == max(j["A11"], j["D"])
    assert j["A13"] == max(j["A12"], j["U"])
    tests = {k: (movements[k][8], *menu.limits(o, h, fo, fh, limits[k])) for k in MAJORITY}
    for key in DIFFERENCE:
        a, b = key.split("-")
        tests[key] = (j[a] - j[b], *gap_limits(o, h, fo, fh, limits[a], limits[b]))
    assert all(low <= point <= high for point, low, high in tests.values())
    return movements, tests


def summarize(rows, tags, unique, mode, draws=None):
    ids, weight = menu.exposures(tags, mode, unique)
    assert sum(weight) == 100 and (draws is None) == (mode != "all")
    members = [tags[i][0] for i in ids]
    panels, steps = {}, {}

    def total(terms):
        return sum(w * x for w, x in zip(weight, terms, strict=True))

    for key in REPORT:
        r = [rows[i][0][key] for i in ids]
        p = {k: total(values) for k, values in zip(menu.METRICS[:9], zip(*r, strict=True), strict=True)}
        assert p["level"] == p["O"] + p["gain"] - p["loss"]
        assert p["Hard"] == p["O"] + p["G"] - p["hard_loss"]
        assert p["C"] == 2 * p["J"] - p["G"]
        assert 0 <= p["J"] <= min(p["G"], p["gain"])
        if p["G"]:
            p["share"] = p["J"] / p["G"]
        part = {k: str(w) for k, w in p.items()}
        part.update(shared=len({g for g, point in zip(members, r, strict=True) if point[7] > 0}),
                    shared_refs=sum(int(point[7] > 0) for point in r))
        panels[key] = part

    for key, before in STEPS:
        delta = [rows[i][0][key][2] - rows[i][0][before][2] for i in ids]
        plus = total(max(v, 0) for v in delta)
        minus = total(max(-v, 0) for v in delta)
        assert plus - minus == F(panels[key]["level"]) - F(panels[before]["level"])
        steps[key + "-" + before] = dict(gain=str(plus), loss=str(minus), net=str(plus - minus),
                                         up=sum(int(v > 0) for v in delta), down=sum(int(v < 0) for v in delta))
    base = F(panels["A11"]["J"])
    plus_d = F(panels["A12"]["J"]) - base
    plus_both = F(panels["A13"]["J"]) - base
    needed = F(panels["Hard"]["G"]) / 2 - base
    assert 0 <= plus_d <= F(panels["D"]["J"])
    assert 0 <= plus_both - plus_d <= F(panels["U"]["J"])
    assert all(F(panels[k]["loss"]) == 0 for k in ("A11", "A12", "A13"))
    data = dict(records=len(ids), components=len(set(members)), arms=panels, steps=steps,
                needed=str(needed), extra_D=str(plus_d), extra_DU=str(plus_both),
                extra_U_given_D=str(plus_both - plus_d))
    if draws is None:
        return data
    tests = {}
    for key in TESTS:
        t = [rows[i][1][key] for i in ids]
        point, low, high = [total(v) for v in zip(*t, strict=True)]
        by_group = [F()] * 173
        for g, w, (y, _, _) in zip(members, weight, t, strict=True):
            by_group[g] += y * w * 173
        center, r, below, through = distribution(by_group, draws, ORDER)
        assert center == point and low <= center <= high and below < ORDER <= through
        if key in MAJORITY:
            assert point == F(panels[key]["C"])
        else:
            a, b = key.split("-")
            assert point == F(panels[a]["J"]) - F(panels[b]["J"])
        decision = int(point > r and low > 0) - int(point < -r and high < 0)
        tests[key] = dict(value=str(point), radius=str(r), band=[str(point-r), str(point+r)],
                          regrade=[str(low), str(high)], active=sum(int(x != 0) for x in by_group),
                          below=below, through=through, sign=decision)
    data["tests"] = tests
    return data


def agreement(selected):
    d, z = ARMS.index("D"), ARMS.index("Z")
    diff = selected["score"][:, d] != selected["score"][:, z]

    def split(mask):
        a, b = selected["score"][mask][:, [d, z]].T
        flags = {k: selected[k][mask][:, [d, z]].any(axis=1) for k in ("tie", "first", "cap")}
        marked = flags["tie"] | flags["cap"]
        return dict(records=len(a), tie=int(flags["tie"].sum()), first=int(flags["first"].sum()),
                    cap=int(flags["cap"].sum()), marked=int(marked.sum()),
                    late_only=int((flags["tie"] & ~flags["first"]).sum()),
                    first_cap=int((flags["first"] & flags["cap"]).sum()),
                    late_only_cap=int((flags["tie"] & ~flags["first"] & flags["cap"]).sum()),
                    D_ahead=int((a > b).sum()), Z_ahead=int((b > a).sum()),
                    unmarked_D_ahead=int(((a > b) & ~marked).sum()),
                    unmarked_Z_ahead=int(((b > a) & ~marked).sum()))
    return dict(equal=split(~diff), different=split(diff))


def analyze(root=hp.DATA, source=None):
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert (ORDER - 1) * 160 < 159 * (DRAWS + 1) <= ORDER * 160 and len(TESTS) * 20 == 160
    tags, unique, new, old, execution = observed(root, root if source is None else source)
    now = (new["tie"] | new["cap"]).astype(bool)
    then = (old["tie"] | old["cap"]).astype(bool)

    def records(kind):
        return [record(dict(zip(ARMS, map(exact, a), strict=True)),
                       dict(zip(ARMS, f.tolist(), strict=True)), list(map(exact, b)), m.tolist())
                for a, f, b, m in zip(new[kind], now, old[kind], then, strict=True)]

    values, literal = records("score"), records("exact")
    samples = counts(173, DRAWS, SEED)
    results = {mode: summarize(literal if mode == "exact" else values, tags, unique, mode,
                               samples if mode == "all" else None)
               for mode in ("all", "exact", "agreement", "unique")}
    by_arm = {}
    for i, key in enumerate(ARMS):
        v = {k: int(new[k][:, i].sum()) for k in ("tie", "cap", "first")}
        by_arm[key] = dict(v, marked=int(now[:, i].sum()), involved=int(now[:, [0, 1, i]].any(1).sum()))
    a = results["all"]
    step = a["steps"]["Z-D"]
    flags = agreement(new)
    assert step["up"] == flags["different"]["Z_ahead"] and step["down"] == flags["different"]["D_ahead"]
    assert flags["different"]["records"] + flags["equal"]["records"] == 834
    return dict(execution=execution, panels=results, flags=by_arm, D_Z=flags,
                seed=SEED, draws=DRAWS, order=ORDER, family=list(TESTS))


if __name__ == "__main__":
    print(json.dumps(analyze(), sort_keys=True, indent=2))
