"""Fixed paired calibrations for the two natural samples and the constructed pairs."""
import numpy as np
from . import arrival_policy as policy
from .balanced_policy import check
from .orientation import near
from .panels import intervals

SEEDS = {'double': 261279, 'triple': 261280, 'window': 261281}
UNITS = {'double': 173, 'triple': 80, 'window': 119}


def labels(panel):
    out = {f: [c+'.'+t for c in policy.CELLS for t in terms]
           for f, terms in policy.families(panel).items()}
    for k, row in out.items():
        assert len(set(row)) == len(row) == {'exchange': 48, 'policies': 42, 'pairing': 60}[k]
    return out


def draws(panel):
    n = UNITS[panel]
    rows = np.random.default_rng(SEEDS[panel]).integers(n, size=(10000, n))
    counts = np.stack([np.bincount(r, minlength=n) for r in rows])
    assert counts.shape == (10000, n) and np.all(counts.sum(1) == n)
    return counts


def bounds(row):
    v, lo, hi, any_lo, any_hi = map(float, row)
    return dict(est=v, adverse=lo, favorable=hi, adverse_any=any_lo, favorable_any=any_hi)


def analyze(matrix, weights, counts, names, seed):
    """Each row is the weighted numerator in one intact unit, including ineligible zeros."""
    check(matrix)
    n = len(weights)
    assert matrix.shape == (n, len(names), 5) and weights.shape == (n,)
    assert weights.min() >= 0 and weights.max() <= 1+1.e-12
    assert not matrix[weights == 0].any()
    assert counts.shape[1] == n and np.all(counts >= 0) and np.all(counts.sum(1) == n)
    den = counts @ weights
    assert den.min() > 0
    point = check(matrix.sum(0)/weights.sum())
    dist = (counts @ matrix[:, :, 0])/den[:, None]
    result = intervals(point[:, 0], dist, names)
    varied = 0
    for name, row in zip(names, point, strict=True):
        item = result['scores'][name]
        near(item['est'], row[0])
        direction = 'unresolved'
        if 'sim_lo' in item:
            varied += 1
            if item['sim_lo'] > 0:
                direction = 'positive'
            elif item['sim_hi'] < 0:
                direction = 'negative'
        else:
            assert item['se'] <= 1.e-12
        item.update(**bounds(row), direction=direction)
    by_unit = matrix[weights > 0, :, 0]/weights[weights > 0, None]
    result.update(seed=seed, planned=len(names), varied=varied, weight=float(weights.mean()),
                  mass_range=[float(den.min()/n), float(den.max()/n)],
                  group_mass=weights.tolist(),
                  totals={k: col.tolist() for k, col in zip(names, matrix[:, :, 0].T, strict=True)},
                  heterogeneity={k: signs(col) for k, col in zip(names, by_unit.T, strict=True)})
    return result


def signs(column):
    """Descriptive unit counts. The tolerance here does not enter interval decisions."""
    return dict(positive=int((column > 1.e-12).sum()), negative=int((column < -1.e-12).sum()),
                zero=int((np.abs(column) <= 1.e-12).sum()),
                minimum=float(column.min()), maximum=float(column.max()))


def display_check(pairing, raw):
    """Raw, unweighted estimates per pair and display. Pair means alone enter inference."""
    names = pairing['simultaneous']
    assert raw.shape == (len(pairing['group_mass']), 2, len(names))
    near(pairing['group_mass'], 1.)
    near(raw.mean(1).T, [pairing['totals'][k] for k in names])
    pairing['by_display'] = {}
    for d in (0, 1):
        pairing['by_display'][str(d)] = {
            k: dict(mean=float(v.mean()), values=v.tolist(), **signs(v))
            for k, v in zip(names, raw[:, d].T, strict=True)}
    pairing['display_agreement'] = {}
    for k, (a, b) in zip(names, raw.T, strict=True):
        pos, neg = (a > 1.e-12) & (b > 1.e-12), (a < -1.e-12) & (b < -1.e-12)
        zeros = (np.abs(a) <= 1.e-12) | (np.abs(b) <= 1.e-12)
        pairing['display_agreement'][k] = dict(both_positive=int(pos.sum()), both_negative=int(neg.sum()),
                                                either_zero=int(zeros.sum()), opposite=int((~(pos | neg | zeros)).sum()))


def positive_region(m, h):
    """Where (1-p)m + ph is strictly positive. A missing limit allows only the other endpoint."""
    def region(lo, hi, left, right):
        return dict(lo=float(lo), hi=float(hi), include_lo=left, include_hi=right)
    if m is None:
        return region(1, 1, True, True) if h is not None and h > 0 else None
    if h is None:
        return region(0, 0, True, True) if m > 0 else None
    if min(m, h) > 0:
        return region(0, 1, True, True)
    if max(m, h) <= 0:
        return None
    root = -m/(h-m)
    assert 0 <= root <= 1
    return region(root, 1, False, True) if h > 0 else region(0, root, True, False)


def mixture(h, m):
    """Support for one p, common to all workloads and independent of difficulty."""
    def minus_upper(row):
        return -row['sim_hi'] if 'sim_hi' in row else None
    return dict(positive=positive_region(m.get('sim_lo'), h.get('sim_lo')),
                negative=positive_region(minus_upper(m), minus_upper(h)))


def decision(family, scores):
    """Apply strict simultaneous gates in one reader and menu, with no fallback to point signs."""
    positive = lambda k: scores[k].get('sim_lo', 0) > 0
    negative = lambda k: scores[k].get('sim_hi', 0) < 0
    if family == 'exchange':
        return dict(majority_Z=positive('T') and positive('R-Q'),
                    majority_U=positive('C-U') and positive('D-Q'), partner_over_U=positive('D'))
    if family == 'policies':
        return dict(beats=[k for k in policy.POLICIES if positive(k)],
                    loses=[k for k in policy.POLICIES if negative(k)])
    assert family == 'pairing'
    higher = positive('H-M')
    wins = {b: positive('H-'+b) for b in policy.RIVALS}
    losses = {b: negative('M-'+b) for b in policy.RIVALS}
    return dict(H_over_M=higher, reversal={b: higher and wins[b] and losses[b] for b in policy.RIVALS},
                reversal_best=higher and all(wins.values()) and any(losses.values()),
                mixture={b: mixture(scores['H-'+b], scores['M-'+b]) for b in policy.RIVALS})


def decisions(family, result):
    return {c: decision(family, {k[len(c)+1:]: r for k, r in result['scores'].items() if k.startswith(c+'.')})
            for c in policy.CELLS}
