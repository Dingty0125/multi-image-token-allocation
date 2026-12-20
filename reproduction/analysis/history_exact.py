"""Compute the specified simultaneous decisions using exact order and inequality tests.

The floating calculation in history_primary is retained as the prespecified numerical
reference. This is the analysis entry point. Both implementations use the same
paired draws and contrasts. Grade totals are integers in units of one half grade.
"""
import argparse
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from math import sqrt
from pathlib import Path

import numpy as np

from . import history_primary as base
from .history_panel import DATA, G, N, GRADES, Panel


def variance_numerator(sample):
    """n * sum(x^2) - sum(x)^2, with unbounded integer accumulators."""
    x = [int(t) for t in sample]
    return len(x) * sum(t*t for t in x) - sum(x)**2


def critical_rank(draws, center, rank):
    draws = np.asarray(draws)
    center = np.asarray(center)
    n, width = draws.shape
    assert draws.dtype == center.dtype == np.int64 and center.shape == (width,)
    assert n > 1 and 1 <= rank <= n
    assert np.all((draws >= -8*N) & (draws <= 8*N)) and np.all((center >= -8*N) & (center <= 8*N))
    # A common factor n(n-1) in every squared standardized deviation drops out.
    moments = [variance_numerator(v.tolist()) for v in draws.T]
    unique = set()
    levels = []
    for j, v in enumerate(moments):
        if not v:
            continue
        delta = np.abs(draws[:, j] - center[j])
        magnitudes, index = np.unique(delta, return_inverse=True)
        choices = [Fraction(int(k)**2, v) for k in magnitudes]
        unique.update(choices)
        levels.append((choices, index.reshape(n)))
    if not levels:
        return moments, None, 0, 0
    values = sorted(unique)
    locations = {a: i for i, a in enumerate(values)}
    maxima = np.zeros(n, np.int64)
    for choices, index in levels:
        encoded = np.array([locations[x] for x in choices], np.int64)
        maxima = np.maximum(maxima, encoded[index])
    chosen = int(np.partition(maxima, rank-1)[rank-1])
    left = int(np.count_nonzero(maxima < chosen))
    equal = int(np.count_nonzero(maxima == chosen))
    assert left < rank <= left + equal
    return moments, values[chosen], left, equal


def limits(center, moment, critical):
    """Return full-panel limits in points, with a separate exact sign decision."""
    y = int(center)
    assert moment > 0 and critical is not None and critical >= 0
    radius2 = critical * moment
    strict = y*y > radius2
    sign = ('positive' if y > 0 else 'negative') if strict else 'open'
    # Compute rounded display values last. Equality at a boundary is always open.
    with localcontext() as ctx:
        ctx.prec = 64
        radius = (Decimal(radius2.numerator) / Decimal(radius2.denominator)).sqrt()
        lo, hi = (float((Decimal(y) + s*radius)*50 / N) for s in (-1, 1))
    assert (lo > 0) == (sign == 'positive') and (hi < 0) == (sign == 'negative')
    assert (y*y == radius2) == (lo == 0 or hi == 0)
    return lo, hi, sign


def correct(info, draws, rank=95000):
    """Use the exact rank for all endpoints and the exact inequalities for all signs."""
    items = info['estimates']
    labels = list(items)
    assert len(labels) == 10
    center = np.array([items[key]['numerator'] for key in labels], np.int64)
    moments, q, left, equal = critical_rank(draws, center, rank)
    n = len(draws)
    critical = sqrt(q * n * (n-1)) if q is not None else None
    assert (info['critical'] is None) == (critical is None)
    if critical is not None:
        assert abs(info['critical'] - critical) < 1e-9
    records = {}
    updates = []
    for i, (name, item) in enumerate(items.items()):
        row = dict(item)
        v = moments[i]
        if not v:
            assert item['sign'] == 'constant' and not item['meets'] and item['se'] == 0
        else:
            lo, hi, sign = limits(center[i], v, q)
            meets = sign == 'positive' or (i % 5 == 4 and sign == 'negative')
            if sign != item['sign']:
                updates.append(dict(contrast=name, initial=item['sign'], exact=sign))
            assert abs(lo - item['lo']) < 1e-9 and abs(hi - item['hi']) < 1e-9
            row.update(lo=lo, hi=hi, se=sqrt(Fraction(v, n*(n-1))) * 50/N, sign=sign, meets=meets)
        records[name] = row
    cert = dict(moment=moment_map(labels, moments), below=left, equal=equal,
                ratio=None if q is None else [q.numerator, q.denominator], changed_decisions=updates)
    return dict(critical=critical, estimates=records, exact=cert)


def moment_map(labels, moments):
    return {name: v for name, v in zip(labels, moments, strict=True)}


def analyze(panels):
    assert [p.model for p in panels] == ['3', '7']
    assert all(np.array_equal(v, panels[1].meta[k]) for k, v in panels[0].meta.items())
    families = {}
    for grade in GRADES:
        a, b = [base.one(p, grade) for p in panels]
        families[grade] = (a[0]+b[0], np.hstack([a[1], b[1]]), a[2]+b[2])
    pooled = np.hstack([v[1] for v in families.values()]).reshape(G, 8, 20).sum(axis=1)
    totals = base.bootstrap(pooled)
    out = {}
    for j, (grade, family) in enumerate(families.items()):
        draws = totals[:, j*10:j*10+10]
        reference = base.summarize(*family, draws)
        out[grade] = correct(reference, draws)
    return dict(seed=base.SEED, replicates=base.DRAWS, order=95000, requests=N, groups=G,
                units_per_grade=2, families=out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    print(json.dumps(analyze([Panel(j, args.data) for j in '37']), indent=2, allow_nan=False))
