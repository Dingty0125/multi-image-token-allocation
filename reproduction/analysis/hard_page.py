"""Compare Hard with seven policies on paired two-page readings, in points."""
import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import preview
from .neutral_precision import exact, rational_text, simultaneous
from .page_onset import DATA, FIELDS, GRADES, MARKS, counts, flag_counts, weighting

KEYS = ("hpeval7", "hpevals")
ARMS = ("000", "001", "Keep", "H", "101", "X", "111", "Z")
B, M, K, H, R, X, O, Z = range(8)
INDEX = ((4, 14, 7, 16, 15, 6, 8, 5), (4, 12, 1, 10, 11, 2, 0, 3))
PAIRS = ((X, H), (Z, H), (H, O), (X, R), (X, K), (Z, O), (X, Z))
ALL = tuple(ARMS[i] + "-" + ARMS[j] for i, j in PAIRS)
KEPT = tuple("kept." + t for t in ALL)
EFFECTS = ALL + KEPT
DESCRIPTIVE = tuple(t for t, pair in zip(KEPT, PAIRS, strict=True) if O in pair)
TERMS = tuple(t for t in EFFECTS if t not in DESCRIPTIVE)
SEED, DRAWS, ORDER = 26122017, 100000, 95001
CUTOFF = .5


def orient(x, slots):
    """Use one representative of each anchor, including both orientations of 111."""
    x, s = np.asarray(x), np.asarray(slots)
    assert s.ndim == 1 and s.dtype.kind in "iu" and np.isin(s, (0, 1)).all()
    assert x.shape == (len(s), 18)
    assert np.array_equal(x[:, [0, 4, 8]], x[:, [9, 13, 17]])
    return np.take_along_axis(x, np.asarray(INDEX)[s], axis=1)


def load(root, folder, name):
    path = root / folder / (name + ".json.gz")
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert data["name"] == name and data["groups"] == 173
    assert isinstance(data["examples"], list) and len(data["examples"]) == 834
    return data


def read(root, key, slots):
    """The original grid supplies request identifiers only. No prior grades enter."""
    data = load(root, "hard_page", key)
    assert data.keys() == {"name", "groups", "examples"}
    rows = data["examples"]
    grid = "mpp" + key[2:]
    original = load(root, "grids", grid)["examples"]
    tags = [tuple(r[k] for k in FIELDS) for r in rows]
    assert tags == sorted(tags) == [tuple(r[k] for k in FIELDS) for r in original]
    assert len({t[:3] for t in tags}) == 834 and all(type(v) is int for t in tags for v in t)
    group, display, _, identity, slot, annotated = np.asarray(tags).T
    assert np.array_equal(np.unique(group), np.arange(173))
    assert np.array_equal(np.unique(display), np.arange(184))
    assert np.array_equal(slot, slots) and np.isin(annotated, (0, 1)).all()
    assert (slot != annotated).sum() == 126
    u, first, inv, n = np.unique(identity, return_index=True, return_inverse=True, return_counts=True)
    assert np.array_equal(u, np.arange(831)) and Counter(n) == {1: 828, 2: 3}
    for col in (group, display, slot):
        assert np.array_equal(col, col[first][inv])
    for row in rows:
        assert set(row) == set(FIELDS + MARKS)
        for k in MARKS:
            assert isinstance(row[k], list) and len(row[k]) == 18
            for v in row[k]:
                if k == "score":
                    assert type(v) in (float, int) and (v == 0 or CUTOFF <= v <= 1)
                    assert (exact(v) == 1) == (v == 1)
                elif k == "length":
                    assert type(v) is int and 1 <= v <= 32
                else:
                    assert type(v) is int and v in (0, 1)
    raw = {k: np.asarray([r[k] for r in rows]) for k in MARKS}
    for k, values in raw.items():
        orient(values, slots)
        if k not in GRADES:
            assert np.array_equal(values, values[first][inv])
    assert np.array_equal(raw["score"] == 1, raw["exact"])
    assert (raw["first"] <= raw["tie"]).all()
    assert ((raw["length"] > 1) | (raw["first"] == raw["tie"])).all()
    assert ((raw["cap"] == 0) | (raw["length"] == 32)).all()
    membership = dict(grid=grid, matched=len(tags), records=len(rows), inputs=len(u),
                      components=len(set(group)), displays=len(set(display)),
                      repeated_records=int((n[inv] > 1).sum()))
    return tags, raw, n[inv] == 1, membership


def credits(z):
    """Intersect each grade with the same ordinary improvement before averaging."""
    z = np.asarray(z)
    assert z.ndim == 2 and z.shape[1] == len(ARMS) and ((0 <= z) & (z <= 1)).all()
    b, o = z[:, [B]], z[:, [O]]
    kept = np.maximum(0, np.minimum(z, o) - b)
    assert (kept[:, B] == 0).all() and (kept <= kept[:, [O]]).all()
    return kept


def contrasts(z, kept=None):
    z = np.asarray(z)
    if kept is None:
        kept = credits(z)
    return np.column_stack([v[:, i] - v[:, j] for v in (z, kept) for i, j in PAIRS])


def rational(z):
    return np.asarray([tuple(map(exact, row)) for row in z], dtype=object)


def components(values, group):
    """Exact component means in points, in increasing order of observed identifiers."""
    _, ids, sizes = np.unique(group, return_inverse=True, return_counts=True)
    assert len(values) == len(group) and len(sizes)
    sums = np.zeros((len(sizes), values.shape[1]), dtype=object)
    np.add.at(sums, ids, values)
    return sums * np.array([F(100, int(n)) for n in sizes])[:, None]


def means(values, group):
    table = components(values, group)
    return table.sum(axis=0) / len(table)


def levels(z, group):
    """Report both sides of every signed difference on the full denominator."""
    z, group = rational(z), np.asarray(group)
    kept = credits(z)
    delta = contrasts(z, kept)
    lost = np.maximum(0, z[:, [O]] - np.maximum(z, z[:, [B]]))
    assert np.array_equal(kept[:, [O]] - kept, lost)
    info = dict(records=len(group), components=len(set(group)),
                positive=counts(group, z[:, O] > z[:, B]), estimates_exact={})
    weights = 100 * weighting(group)
    parts = (("all", z, ARMS), ("kept", kept, ARMS), ("effects", delta, EFFECTS),
             ("gains", np.maximum(0, delta), EFFECTS), ("losses", np.maximum(0, -delta), EFFECTS),
             ("forfeited", lost[:, [H, Z]], ("H", "Z")))
    for field, values, names in parts:
        result = means(values, group)
        assert np.allclose(result.astype(float), weights @ values.astype(float), rtol=0, atol=1e-10)
        info[field] = dict(zip(names, map(float, result), strict=True))
        info["estimates_exact"][field] = dict(zip(names, map(rational_text, result), strict=True))
    for t in EFFECTS:
        assert abs(info["gains"][t] - info["losses"][t] - info["effects"][t]) < 1e-12
    return info


def envelope(row, flags):
    """Optimize each contrast over one shared value per call within the record.

    Each ordering of the free grades gives linear credit, so its extrema occur at
    0, 1 or a fixed grade. Only the two candidates and their anchors can matter.
    """
    z, free = tuple(map(exact, row)), tuple(flags)
    assert len(z) == len(free) == len(ARMS)
    overall, kept = [], []
    for i, j in PAIRS:
        # When j is O, the same O value sets eligibility and grades the comparator.
        active = sorted({B, O, i, j})
        knots = {F(), F(1)} | {z[a] for a in active if not free[a]}
        trials = product(*(knots if free[a] else (z[a],) for a in active))
        direct, retained = [], []
        for sample in trials:
            v = dict(zip(active, sample, strict=True))
            direct.append(v[i] - v[j])
            left = max(F(), min(v[i], v[O]) - v[B])
            right = max(F(), min(v[j], v[O]) - v[B])
            retained.append(left - right)
        overall.append((min(direct), max(direct)))
        kept.append((min(retained), max(retained)))
    return np.asarray(overall + kept, dtype=object)


def sensitivity(z, flags, group):
    """Independently relaxing repeated reference records gives outer bounds."""
    z, flags = rational(z), np.asarray(flags, dtype=bool)
    assert flags.shape == z.shape
    point = contrasts(z)
    bounds = np.repeat(point[:, :, None], 2, axis=2)
    for i in np.flatnonzero(flags.any(axis=1)):
        bounds[i] = envelope(z[i], flags[i])
    assert (bounds[:, :, 0] <= point).all() and (bounds[:, :, 1] >= point).all()
    result = means(bounds.reshape(len(z), -1), group).reshape(len(EFFECTS), 2)
    outer = dict(zip(EFFECTS, result.tolist(), strict=True))
    assert all(outer[t][1] <= 0 for t in DESCRIPTIVE)
    return outer


def decide(info, outer, estimates):
    """Use rational endpoints for all sign checks, independent of printed precision."""
    info["outer"] = {t: list(map(float, v)) for t, v in outer.items()}
    info["outer_exact"] = {t: list(map(rational_text, v)) for t, v in outer.items()}
    info["forfeited_bounds"] = {a: [-float(x) if x else 0. for x in reversed(outer["kept." + a + "-111"])]
                                for a in ("H", "Z")}
    info["intervals"] = {}
    for t, e in zip(TERMS, estimates, strict=True):
        assert info["effects"][t] == e["value"]
        lo, hi = outer[t]
        assert lo <= hi and float(lo) <= e["value"] <= float(hi)
        b = e["bootstrap_direction"]
        assert (b is None) == (e["low"] is None and e["high"] is None and e["se"] is None)
        if b is None:
            f, direction, status = None, None, "constant"
        else:
            f = int(lo > 0) - int(hi < 0)
            if "underflow" not in e:
                assert b == int(e["low"] > 0) - int(e["high"] < 0)
            direction = b if b == f else 0
            status = {-1: "negative", 0: "unresolved", 1: "positive"}[direction]
        info["status"][t] = status
        info["intervals"][t] = dict(e, value_exact=info["estimates_exact"]["effects"][t],
                                    bounds=info["outer"][t], bounds_exact=info["outer_exact"][t],
                                    flag_direction=f, direction=direction, status=status)


def analyze(root=DATA):
    if not __debug__:
        raise RuntimeError("enable assertions")
    root = Path(root)
    slots = preview.replay(root / "preview.json.gz")
    panels, tables, bounds = {}, [], {}
    shared = None
    for key in KEYS:
        tags, x, single, membership = read(root, key, slots)
        if shared is None:
            shared = tags
        assert tags == shared and single.sum() == 828
        group, _, _, identity, side, annotated = np.asarray(tags).T
        marks = {k: x[k].astype(bool) for k in ("tie", "cap", "first")}
        marks["free"] = marks["tie"] | marks["cap"]
        marks["stop32"] = (x["length"] == 32) & ~marks["cap"]
        flags = {k: orient(v, slots) for k, v in marks.items()}
        panel = dict(membership=membership, misses=counts(group, side != annotated),
                     all_flags={k: flag_counts(v, group, identity) for k, v in marks.items()},
                     flags={k: flag_counts(v, group, identity) for k, v in flags.items()})
        for grade in GRADES:
            z = rational(orient(x[grade], slots))
            info = levels(z, group)
            info["status"] = dict.fromkeys(EFFECTS, "descriptive")
            info["without_repeats"] = levels(z[single], group[single])
            if grade == "score":
                bounds[key] = sensitivity(z, flags["free"], group)
                selected = [EFFECTS.index(t) for t in TERMS]
                tables.append(components(contrasts(z)[:, selected], group))
            panel[grade] = info
        panels[key] = panel
    table = np.column_stack(tables)
    assert table.shape == (173, 24)
    estimates, boot = simultaneous(table, draws=DRAWS, order=ORDER, seed=SEED)
    for i, key in enumerate(KEYS):
        start = i * len(TERMS)
        decide(panels[key]["score"], bounds[key], estimates[start:start + len(TERMS)])
    return dict(arms=list(ARMS), labels={a: "Hard" if a == "H" else a for a in ARMS},
                native_codes={"H": "E", "Keep": "H"},
                indices={str(i): list(row) for i, row in enumerate(INDEX)},
                terms=list(TERMS), descriptive_terms=list(DESCRIPTIVE),
                threshold=dict(anls=CUTOFF, inclusive=True),
                denominator=dict(records=len(shared), components=len(table), scale=100,
                                 weighting="equal records within equally weighted components"),
                bootstrap=boot, panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    print(json.dumps(analyze(parser.parse_args().data), sort_keys=True, indent=2, allow_nan=False))
