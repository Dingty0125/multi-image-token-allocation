"""Paired fetch and reuse on pre-averaged physical inputs (note 365).

Each row contains 21 grades in ACTIONS order. Average all references for one
input before calling these functions. All values, standard errors and limits
are in raw credit units. Multiply by 100 to report percentage points.
"""
from fractions import Fraction
from math import frexp, fsum, sqrt

import numpy as np


STEPS = (0, 1, 2, 4, 8, 12, 14, 15, 16)
ACTIONS = tuple(f'{k}{s}' for k in 'UX' for s in STEPS) + ('V8', 'V14', 'Hard16')
B, M, C, O, X, T = map(ACTIONS.index, ('U8', 'U14', 'V8', 'V14', 'X14', 'Hard16'))
U5 = [ACTIONS.index(f'U{s}') for s in (0, 2, 8, 14, 16)]
OTHERS = [j for j in range(C) if j != B]
TERMS = ('O-B', 'O-M', 'O-X14', 'O-Hard16', 'O-Z', '2L-G')
PANELS = ('long', 'external')
STRATA = ('neither', 'gain', 'loss', 'maintained')
CELLS = ('neither', 'only_C', 'only_M', 'both')
SEED = 261365
DRAWS = 100_000
ORDER = 95_000
GUARD = 1e-10 / 100


def _scores(scores):
    a = np.asarray(scores)
    if a.ndim != 2 or a.shape[1] != len(ACTIONS) or not len(a) or a.dtype.kind not in 'biuf':
        raise ValueError('expected a nonempty numeric grade table with 21 columns')
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError('expected finite grades in [0,1]')
    return a.astype(float, copy=False)


def _weights(weights, n):
    w = np.asarray(weights)
    if w.shape != (n,) or w.dtype.kind not in 'iufO':
        raise ValueError('expected one finite positive weight per input')
    w = w.astype(float, copy=False)
    if not np.isfinite(w).all() or not (w > 0).all():
        raise ValueError('expected one finite positive weight per input')
    # Scale by a power of two so large weights can be summed without overflow.
    w = np.ldexp(w, -frexp(w.max())[1])
    if not (w > 0).all() or not (w / fsum(w) > 0).all():
        raise ValueError('lost input weight during normalization')
    return w


def _averager(weights, n):
    w = _weights(weights, n)
    mass = fsum(w)

    def mean(column):
        return fsum(w * column) / mass

    return mean


def _primary(a):
    o = a[:, O]
    z = a[:, :C].max(axis=1)
    g = np.maximum(o - a[:, B], 0.)
    lost = np.maximum(o - z, 0.)
    fixed = o[:, None] - a[:, [B, M, X, T]]
    return np.column_stack((fixed, o - z, 2 * lost - g)), z, g, lost


def _recovery(a):
    """Length of the common threshold interval for each B/O row and M/C column."""
    passed = (np.arange(16).reshape(4, 4, 1) & [8, 4, 2, 1]) != 0
    grades = a[:, [B, O, M, C]][:, None, None, :]
    upper = np.where(passed, grades, 1.).min(axis=-1)
    lower = np.where(passed, 0., grades).max(axis=-1)
    return np.maximum(upper - lower, 0.)


def per_request(scores):
    """Return one array per quantity. Primary has shape (n,6), recovery (n,4,4)."""
    a = _scores(scores)
    primary, z, g, lost = _primary(a)
    b, m, c, o, x, t = a[:, [B, M, C, O, X, T]].T
    w5 = a[:, U5].max(axis=1)
    w = a[:, :len(STEPS)].max(axis=1)
    return dict(B=b, M=m, C=c, O=o, X14=x, Hard16=t, W5=w5, W=w, Z=z, G=g, L=lost,
                L5=np.maximum(o - w5, 0.), LW=np.maximum(o - w, 0.),
                U_gain=np.maximum(np.minimum(o, w) - b, 0.),
                X_gain=np.maximum(np.minimum(o, z) - w, 0.),
                loss=np.maximum(b - o, 0.), reverse=np.maximum(z - o, 0.),
                primary=primary, recovery=_recovery(a),
                **{'X8-C': a[:, ACTIONS.index('X8')] - c, 'M-C': m - c})


def bounds(scores, flags):
    """Sharp per-input limits in TERMS order, shape (n,2,6) with lower first.

    Each flagged call can receive any grade in [0,1] independently. Optimize
    each contrast separately, reusing the same grade everywhere a call occurs.
    """
    a = _scores(scores)
    free = np.asarray(flags)
    if free.shape != a.shape or free.dtype != bool:
        raise ValueError('expected one boolean flag per grade')
    lo, hi = np.where(free, 0., a), np.where(free, 1., a)
    out = np.empty((len(a), 2, len(TERMS)))
    for j, (u, v) in enumerate(((lo, hi), (hi, lo))):
        out[:, j, :4] = u[:, [O]] - v[:, [B, M, X, T]]
        out[:, j, 4] = u[:, O] - v[:, :C].max(axis=1)

    # The maximum r of the other 17 calls fills [r0,r1] by continuity.
    # For fixed o,b the last contrast decreases weakly with r, so taking
    # r1 for the minimum and r0 for the maximum is sharp. In each ordering
    # of o,b,r the expression is affine. Every tied set at a vertex must
    # touch an interval endpoint or it could move in both directions.
    # Clipping all six endpoints retains every such feasible equality.
    r0, r1 = (v[:, OTHERS].max(axis=1) for v in (lo, hi))
    ends = np.column_stack((lo[:, [O, B]], hi[:, [O, B]], r0, r1))
    o = np.clip(ends, lo[:, [O]], hi[:, [O]])[:, :, None]
    b = np.clip(ends, lo[:, [B]], hi[:, [B]])[:, None, :]
    g = np.maximum(o - b, 0.)
    for j, (r, extreme) in enumerate(((r1, np.min), (r0, np.max))):
        lost = np.maximum(o - np.maximum(b, r[:, None, None]), 0.)
        out[:, j, 5] = extreme(2 * lost - g, axis=(1, 2))
    return out


def stability(scores, flags, weights):
    """Each input has separate free grades, so the weighted endpoints are sharp."""
    limits = bounds(scores, flags)
    mean = _averager(weights, len(limits))
    return {name: [mean(v) for v in limits[:, :, j].T] for j, name in enumerate(TERMS)}


def _changes(a, mean, rows):
    """Entry i,j compares i against j on identical inputs. Transpose for losses."""
    labels = ACTIONS + ('W5', 'W', 'Z')
    values = np.column_stack((a, rows['W5'], rows['W'], rows['Z']))
    counts, higher, positive = [], [], []
    for column in values.T:
        diff = column[:, None] - values
        wins = diff > 0
        counts.append(wins.sum(axis=0).tolist())
        higher.append([mean(v) for v in wins.T])
        positive.append([mean(v) for v in np.maximum(diff, 0.).T])
    return dict(actions=list(labels), higher_count=counts, higher=higher, positive=positive)


def summary(scores, weights, changes=True):
    """Weighted descriptive statistics. Ratios divide panel means when G is positive."""
    a = _scores(scores)
    mean = _averager(weights, len(a))
    rows = per_request(a)
    stats = {name: mean(v) for name, v in rows.items() if v.ndim == 1}
    stats['primary'] = {k: mean(v) for k, v in zip(TERMS, rows['primary'].T, strict=True)}
    stats['levels'] = levels = {k: mean(v) for k, v in zip(ACTIONS, a.T, strict=True)}
    best = max(levels[k] for k in ACTIONS[:C])
    winners = [k for k in ACTIONS[:C] if levels[k] == best]
    stats['best_fixed'] = {'actions': winners, 'value': best, 'O-best': stats['O'] - best}
    stats['ratios'] = {k + '/G': stats[k] / stats['G'] if stats['G'] > 0 else None
                       for k in ('L', 'LW', 'L5', 'U_gain', 'X_gain')}
    stats['recovery'] = {name: {cell: mean(rows['recovery'][:, i, j])
                                for j, cell in enumerate(CELLS)}
                         for i, name in enumerate(STRATA)}
    if changes:
        stats['changes'] = _changes(a, mean, rows)
    return stats


def _clusters(scores, weights, ids, total):
    """Keep the original population, with zero numerator and mass for inactive units."""
    a = _scores(scores)
    w = _weights(weights, len(a))
    ids = np.asarray(ids)
    if isinstance(total, bool) or not isinstance(total, (int, np.integer)) or total < 1:
        raise ValueError('expected a positive cluster count')
    if (ids.shape != w.shape or ids.dtype.kind not in 'iu'
            or ids.min() < 0 or ids.max() >= total):
        raise ValueError('expected zero-based integer cluster IDs in the original population')
    ids = ids.astype(np.intp, copy=False)
    # Use the exact original weights. In particular four quarters and three
    # thirds carry identical mass in a merged group. Converting 1/3 to binary
    # first can turn truly constant contrasts into spurious signed findings.
    # Normalize only after all cluster numerators and masses are accumulated.
    raw = np.asarray(weights, dtype=object).tolist()
    sums = np.zeros((int(total), len(TERMS) + 1), dtype=object)
    for group, case, weight in zip(ids, a, raw, strict=True):
        if isinstance(weight, np.generic):
            weight = weight.item()
        p = Fraction(weight)
        b, m, o, x, t = (Fraction(float(case[k])) for k in (B, M, O, X, T))
        z = Fraction(float(case[:C].max()))
        row = (o-b, o-m, o-x, o-t, o-z, 2*max(0, o-z)-max(0, o-b))
        sums[group, :-1] += [p * v for v in row]
        sums[group, -1] += p
    mass = sums[:, -1].sum()
    center = sums[:, :-1].sum(axis=0) / mass
    sums[:, :-1] -= sums[:, [-1]] * center
    return np.asarray(center, float), np.asarray(sums / mass, float)


def _draws(matrix, rng):
    """Draw a full cluster population each time with a common multiplicity per row."""
    total = len(matrix)
    samples = np.empty((DRAWS, len(TERMS)))
    batch = max(1, 131072 // total)
    for start in range(0, DRAWS, batch):
        n = min(batch, DRAWS - start)
        draw = rng.integers(total, size=(n, total))
        draw += np.arange(n)[:, None] * total
        counts = np.bincount(draw.ravel(), minlength=n * total).reshape(n, total)
        sums = np.einsum('ij,jk->ik', counts, matrix)
        if not (sums[:, -1] > 0).all():
            raise ValueError('zero-mass draw invalidates the whole family')
        samples[start:start+n] = sums[:, :-1] / sums[:, [-1]]
    return samples


def _simultaneous(deviations):
    """Use sample deviations and the 95,000th order statistic without interpolation."""
    if len(deviations) != DRAWS or not np.isfinite(deviations).all():
        raise ArithmeticError('expected a complete finite bootstrap family')
    active = np.ptp(deviations, axis=0) > 0.
    se = np.zeros(deviations.shape[1])
    if not active.any():
        return se, None
    x = deviations[:, active]
    se[active] = x.std(axis=0, ddof=1)
    if not np.isfinite(se).all() or not (se[active] > 0).all():
        raise ArithmeticError('invalid bootstrap standard deviation')
    maxima = np.max(np.abs(x) / se[active], axis=1)
    critical = float(np.partition(maxima, ORDER - 1)[ORDER - 1])
    return se, critical


def _sign(low, high):
    if low > GUARD:
        return 1
    if high < -GUARD:
        return -1
    return 0


def _direct_totals(scores, weights, ids, total):
    """Independent arithmetic for the near-zero replay.

    Take the minimum over pairwise differences to the 18 controls. Center
    each input before grouping. Keep both operations exact until the final
    array is ready for the direct indexed bootstrap.
    """
    rows = []
    for record in np.asarray(scores):
        observed = Fraction(float(record[19]))
        differences = [observed - Fraction(float(v)) for v in record]
        closest = min(differences[:18])
        loss = max(closest, 0)
        gain = max(differences[4], 0)
        rows.append([differences[i] for i in (4, 6, 15, 20)] + [closest, loss + loss - gain])
    exact = [Fraction(v.item() if isinstance(v, np.generic) else v) for v in weights]
    mass = sum(exact)
    norm = [p / mass for p in exact]
    center = [sum(x * p for x, p in zip(col, norm, strict=True)) for col in zip(*rows)]
    totals = [[Fraction(0)] * 7 for _ in range(total)]
    for group, p, row in zip(ids, norm, rows, strict=True):
        totals[group][6] += p
        for i, (x, c) in enumerate(zip(row, center, strict=True)):
            totals[group][i] += (x - c) * p
    return np.asarray(center, float), np.asarray(totals, float)


def _verify_near(panels, active, low, high, near):
    """Replay close calls with direct indexed draws, accurate sums and a full sort."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    centers, samples = [], []
    for scores, weights, ids, total in panels:
        center, sums = _direct_totals(scores, weights, ids, total)
        centers.append(center)
        out = np.empty((DRAWS, len(TERMS)))
        batch = max(1, 32768 // total)
        for j in range(0, DRAWS, batch):
            index = rng.integers(total, size=(min(batch, DRAWS - j), total))
            totals = sums[index].sum(axis=1)
            if not (totals[:, -1] > 0).all():
                raise ValueError('zero-mass draw invalidates the whole family')
            out[j:j+batch] = totals[:, :-1] / totals[:, [-1]]
        samples.append(out)
    center = np.concatenate(centers)
    deviations = np.column_stack(samples)
    if not np.array_equal(np.ptp(deviations, axis=0) > 0, active):
        raise ArithmeticError('independent variance flags disagree')
    maxima = np.zeros(DRAWS)
    se = np.zeros(len(center))
    for j in np.flatnonzero(active):
        v = deviations[:, j]
        se[j] = sqrt(fsum((v - fsum(v) / DRAWS) ** 2) / (DRAWS - 1))
        if not se[j] > 0:
            raise ArithmeticError('independent scale check failed')
        maxima = np.maximum(maxima, np.abs(v) / se[j])
    radius = sorted(maxima)[ORDER - 1] * se
    for j in np.flatnonzero(near):
        left, right = center[j] - radius[j], center[j] + radius[j]
        if (max(abs(low[j] - left), abs(high[j] - right)) > GUARD / 10
                or _sign(left, right) != _sign(low[j], high[j])):
            raise ArithmeticError('independent boundary check failed')


def family(long, external):
    """One joint family of 12 contrasts.

    Each argument is (scores, weights, cluster_ids, total_clusters). Pass the
    broader IDs and population sizes in a separate call with the same weights.
    Each call restarts PCG64 and consumes all MP draws before the external draws.
    Constant terms have no limits and sign zero. Both signs use the registered
    point tolerance. Limits within ten times that tolerance get a second replay.
    """
    panels = (long, external)
    blocks = [_clusters(*panel) for panel in panels]
    center = np.concatenate([c for c, _ in blocks])
    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = np.column_stack([_draws(matrix, rng) for _, matrix in blocks])
    se, critical = _simultaneous(samples)
    radius = (critical or 0.) * se
    low, high = center - radius, center + radius
    near = (se > 0) & (np.minimum(abs(low), abs(high)) <= 10 * GUARD)
    if near.any():
        _verify_near(panels, se > 0, low, high, near)
    names = [f'{panel}.{term}' for panel in PANELS for term in TERMS]
    interval = {}
    for j, name in enumerate(names):
        row = dict(value=float(center[j]), se=float(se[j]), low=None, high=None, sign=0)
        if se[j] > 0:
            row.update(low=float(low[j]), high=float(high[j]), sign=_sign(low[j], high[j]))
        interval[name] = row
    supported = {k: all(interval[f'{k}.{term}']['sign'] == 1 for term in TERMS[:3]) for k in PANELS}
    return dict(seed=SEED, replicates=DRAWS, order=ORDER, critical=critical,
                groups=[len(m) for _, m in blocks],
                active=[int(np.count_nonzero(m[:, -1])) for _, m in blocks],
                interval=interval, supported=supported,
                checked_near_zero=[k for k, close in zip(names, near, strict=True) if close])
