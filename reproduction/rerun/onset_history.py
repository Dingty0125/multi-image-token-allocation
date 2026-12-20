"""Retrospective 288-site onset comparison from the four original anonymous grids.

Run python -m rerun.onset_history from reproduction. Each supplement row uses the
same (group, display, iteration) and raw nine-cell order as its grid. Its four
additional vectors give full-prefix literal grades and caps and both first-step
tie indicators. The source archives, strings and identifiers are unnecessary.

Matrix rows are full prefix, columns question onward. Changes subtract full
prefix. Each B/O stratum and every flag bound is in counts. For contributions
in points multiply by 100 and divide by the panel's full request count, as for
the H estimates and limits. Flags refer to the eight selected B/M/C/O calls.
The two diagonal copies share grades except in delta_H_independent.
"""
import argparse
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
SUPPLEMENT = "onset_history.json.gz"
DATASETS = (("mheval3", "mheval7"), ("mceval3", "mceval7"))
# Pair count, preview misses, and previously reported overall M-C numerators
# (full prefix, question onward) under the default grade.
REFERENCE = {"mheval3": (136, 86, 9, 180), "mheval7": (136, 58, -33, 210),
             "mceval3": (36, 8, -4, 36), "mceval7": (36, 4, -5, 17)}
KEY = ("group", "display", "iteration")
EXTRA = ("whole_exact", "whole_cap", "whole_tie", "tie")
BMCO = ((4, 5, 7, 8), (4, 3, 1, 0))
LEVELS = ("H_full", "H_question", "delta_H")
SWITCHES = ("C_to_M", "M_to_C")
SEED, DRAWS, ORDER = 261397, 100_000, 95_000


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def digest(obj):
    raw = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def require_bits(bits):
    assert len(bits) == 9 and all(type(x) is int and x in (0, 1) for x in bits)


def joined(key, grid, extra):
    groups, misses = REFERENCE[key][:2]
    assert (grid["name"], grid["groups"]) == (key, groups)
    assert set(extra) == {"grid_sha256", "examples"} and extra["grid_sha256"] == digest(grid)
    rows = grid["examples"]
    merged = []
    # These IDs occur once each, in this order in both readers. Slots can differ.
    keys = product(range(groups), range(2), range(4))
    for at, old, add in zip(keys, rows, extra["examples"], strict=True):
        assert set(add) == set(KEY + EXTRA) and set(old).isdisjoint(EXTRA)
        for row in (old, add):
            assert all(type(row[k]) is int for k in KEY)
            assert tuple(row[k] for k in KEY) == at
        _, f, j = at
        assert type(old["annotated"]) is int and old["annotated"] == f ^ (j // 2) ^ (j % 2)
        assert type(old["slot"]) is int and old["slot"] in (0, 1)
        for field in ("whole_prefix", "score", "exact", "cap"):
            require_bits(old[field])
        for field in EXTRA:
            require_bits(add[field])
        assert old["whole_prefix"][::4] == old["score"][::4]
        assert all(add["whole_" + k][::4] == old[k][::4] for k in ("exact", "cap"))
        assert add["whole_tie"][::4] == add["tie"][::4]
        merged.append(old | add)
    assert len(rows) == groups * 8 and sum(x["annotated"] != x["slot"] for x in rows) == misses
    # Apply the original signed slot once, identically for both onsets, grades and flags.
    take = np.array([BMCO[x["slot"]] for x in rows])

    def extract(whole, question):
        values = np.array([[row[whole], row[question]] for row in merged], dtype=np.int64)
        return np.take_along_axis(values, take[:, None, :], axis=2)

    grades = dict(default=extract("whole_prefix", "score"), literal=extract("whole_exact", "exact"))
    cap = extract("whole_cap", "cap").astype(bool)
    tie = extract("whole_tie", "tie").astype(bool)
    assert all(np.array_equal(v[:, 0, ::3], v[:, 1, ::3]) for v in (*grades.values(), cap, tie))
    return grades, cap, tie


@lru_cache(None)
def extrema(pattern):
    """Optimize each quantity on one request. A 2 denotes a freely regraded call."""
    options = [(0, 1) if x == 2 else (x,) for x in pattern]
    shared, relaxed = [], []
    for b, m, c, o, b2, m2, c2, o2 in product(*options):
        h = (1 - b) * o * (m - c)
        h2 = (1 - b2) * o2 * (m2 - c2)
        relaxed.append(h2 - h)
        if (b, o) == (b2, o2):
            a, z = int(h == -1 and h2 == 1), int(h == 1 and h2 == -1)
            shared.append((h, h2, h2 - h, a, z, a + z))
    assert shared
    return [(min(v), max(v)) for v in (*zip(*shared, strict=True), relaxed)]


def sensitivity(grades, flags, observed):
    patterns = np.where(flags, 2, grades).reshape(len(grades), 8)
    bounds = np.asarray([extrema(tuple(v)) for v in patterns.tolist()])
    assert (bounds[:, -1, 0] <= bounds[:, 2, 0]).all()
    assert (bounds[:, -1, 1] >= bounds[:, 2, 1]).all()
    assert (bounds[:, :, 0] <= observed).all() and (observed <= bounds[:, :, 1]).all()
    names = LEVELS + SWITCHES + ("direct", "delta_H_independent")
    return dict(zip(names, bounds.sum(axis=0).tolist(), strict=True))


def gap(values):
    """M minus C on a fixed subset, in signed counts."""
    full, question = map(int, values.sum(axis=0))
    return dict(n=len(values), full=full, question=question, change=question-full)


def summarize(grades, flags):
    b, m, c, o = grades.transpose(2, 0, 1)
    gains = (b == 0) & (o == 1)
    assert np.array_equal(b[:, 0], b[:, 1]) and np.array_equal(o[:, 0], o[:, 1])
    assert np.array_equal(gains[:, 0], gains[:, 1])
    gain = gains[:, 0]
    cells = 2*m + c
    full, question = cells.T
    matrix = np.bincount((4*full + question)[gain], minlength=16).reshape(4, 4)
    diff = m - c
    paired = diff * gains
    terms = np.column_stack((paired, paired[:, 1] - paired[:, 0]))
    signs = np.array([0, -1, 1, 0])
    assert matrix.sum() == gain.sum()
    assert np.array_equal(terms.sum(axis=0), [
        signs @ matrix.sum(axis=1), matrix.sum(axis=0) @ signs,
        (matrix * (signs[None, :] - signs[:, None])).sum()])
    forward = gain & (full == 1) & (question == 2)
    reverse = gain & (full == 2) & (question == 1)
    assert forward.sum() == matrix[1, 2] and reverse.sum() == matrix[2, 1]
    assert np.array_equal(terms[:, 2] == 2, forward)
    assert np.array_equal(terms[:, 2] == -2, reverse)
    observed = np.column_stack((terms, forward, reverse, forward | reverse, terms[:, 2]))
    bounds = sensitivity(grades, flags, observed)
    clear = ~flags.any(axis=(1, 2))
    strata = {f"{u}{v}": gap(diff[(b[:, 0] == u) & (o[:, 0] == v)])
              for u, v in product(range(2), repeat=2)}
    overall = gap(diff)
    assert all(sum(s[k] for s in strata.values()) == value for k, value in overall.items())
    assert strata["01"]["change"] == terms[:, 2].sum()
    summary = dict(gains=int(gain.sum()), changed=int(matrix.sum() - matrix.trace()),
                   matrix=matrix.tolist(), C_to_M=int(forward.sum()), M_to_C=int(reverse.sum()),
                   clear_C_to_M=int((forward & clear).sum()), clear_M_to_C=int((reverse & clear).sum()),
                   strata=strata, overall=overall, bounds=bounds)
    return summary, terms.reshape(-1, 8, 3).sum(axis=1)


def bootstrap(blocks, rng):
    """One draw of pair multiplicities per dataset shared across all twelve columns."""
    size, width = blocks.shape
    assert width == 12 and blocks.dtype == np.int64
    out = np.empty((DRAWS, width), np.int64)
    center = blocks.sum(axis=0)
    for start in range(0, DRAWS, 512):
        chunk = out[start:start+512]
        draws = rng.integers(size, size=(len(chunk), size))
        chunk[:] = blocks[draws].sum(axis=1) - center
    assert np.array_equal(np.ptp(out, axis=0) == 0, np.ptp(blocks, axis=0) == 0)
    return out


def critical_value(deviations, order):
    """Rank squared standardized deviations exactly using the integer counts."""
    n = len(deviations)
    assert n > 1 and 1 <= order <= n
    assert deviations.dtype == np.int64
    assert n * max(abs(int(deviations.min())), abs(int(deviations.max())))**2 <= np.iinfo(np.int64).max
    variances, unique, indices = [], set(), []
    for x in deviations.T:
        var = Fraction(n*int(x @ x) - int(x.sum())**2, n*(n-1))
        variances.append(var)
        if var:
            values, index = np.unique(abs(x), return_inverse=True)
            ratios = [int(t)**2 / var for t in values]
            unique.update(ratios)
            indices.append((ratios, index))
    assert np.allclose(np.sqrt(np.array(variances, float)), deviations.std(axis=0, ddof=1))
    if not indices:
        return variances, None, 0, 0
    sorted_ratios = sorted(unique)
    rank = {v: j for j, v in enumerate(sorted_ratios)}
    maxima = np.zeros(n, dtype=np.int64)
    for ratios, index in indices:
        encoded = np.array([rank[r] for r in ratios])
        maxima = np.maximum(maxima, encoded[index])
    selected = int(np.partition(maxima, order - 1)[order - 1])
    below, equal = int((maxima < selected).sum()), int((maxima == selected).sum())
    assert below < order <= below + equal
    return variances, sorted_ratios[selected], below, equal


def estimate(numerator, denominator, variance, critical_sq):
    """Denominators cancel in the pivot. Report all three estimates in points."""
    y = int(numerator)
    unit = 100 / denominator
    row = dict(numerator=y, point=unit*y, se=unit*sqrt(variance),
               observed="positive" if y > 0 else "negative" if y < 0 else "zero")
    if not variance:
        return dict(**row, sign="constant")
    radius_sq = critical_sq * variance
    radius = sqrt(radius_sq)
    sign = row["observed"] if y*y > radius_sq else "open"
    row.update(low=unit*(y-radius), high=unit*(y+radius), sign=sign)
    return row


def report(data=DATA, supplement=None):
    if not __debug__:
        raise RuntimeError("enable assertions")
    if supplement is None:
        supplement = read(data / SUPPLEMENT)
    assert set(supplement) == set(REFERENCE)
    panels, targets, resamples = {}, [], []
    rng = np.random.Generator(np.random.PCG64(SEED))
    for keys in DATASETS:
        blocks = []
        for key in keys:
            grid = read(data / "grids" / (key + ".json.gz"))
            grades, cap, tie = joined(key, grid, supplement[key])
            n = len(cap)
            panel = dict(groups=n//8, requests=n, misses=REFERENCE[key][1],
                         capped_requests=int(cap.any(axis=(1, 2)).sum()),
                         tied_requests=int(tie.any(axis=(1, 2)).sum()),
                         flagged_requests=int((cap | tie).any(axis=(1, 2)).sum()))
            for label, values in grades.items():
                summary, grouped = summarize(values, cap | tie)
                panel[label] = summary
                blocks.append(grouped)
                targets.append((summary, grouped.sum(axis=0), n))
            old = panel["default"]["overall"]
            assert (old["full"], old["question"]) == REFERENCE[key][2:]
            panels[key] = panel
        resamples.append(bootstrap(np.column_stack(blocks), rng))
    delta = np.column_stack(resamples)
    assert delta.shape == (DRAWS, 24)
    variances, q, below, equal = critical_value(delta, ORDER)
    it = iter(variances)
    for target, totals, n in targets:
        for name, total in zip(LEVELS, totals, strict=True):
            target[name] = estimate(total, n, next(it), q)
    assert next(it, None) is None
    family = dict(contrasts=len(variances), seed=SEED, draws=DRAWS, order=ORDER,
                  critical=None if q is None else sqrt(q), below=below, equal=equal)
    return dict(K=288, T=288, rows="full_prefix", columns="question_onward",
                cells=["neither", "C_only", "M_only", "both"], bootstrap=family, panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    print(json.dumps(report(parser.parse_args().data), allow_nan=False))
