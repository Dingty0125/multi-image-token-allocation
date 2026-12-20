"""Reconstruct the 12 signed document contrasts without importing study estimators.

Read the anonymous scan and grade files in their original order. Derive both
clusterings from an undirected graph. Work in exact rational arithmetic through
aggregation. An integer bootstrap with an independent multiplicity calculation
then checks the two reports. Invoke with the JSON from analysis.fetch_application.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import chain
from math import fsum, gcd, lcm, sqrt
from pathlib import Path
import gzip
import json

import numpy as np


TERMS = ('O-B', 'O-M', 'O-X14', 'O-Hard16', 'O-Z', '2L-G')
PANELS = ('long', 'external')
LEVELS = (0, 1, 2, 4, 8, 12, 14, 15, 16)
MENU = tuple(f'{x}{n}' for x in ('U', 'X') for n in LEVELS) + ('V8', 'V14', 'Hard16')
FAMILIES = {'primary': (396, 119), 'wider': (315, 114)}
DATA = Path(__file__).resolve().parents[1] / 'data' / 'transfer'


def groups(files, mp, wide):
    """Number components in the order of their first original member."""
    key = 'unit' if mp else 'content'
    original = range(396) if mp else list(dict.fromkeys(row[key] for row in files))
    graph = {i: set() for i in original}
    if wide:
        # Include page-pixel and question hashes as typed vertices. Never
        # merge a pixel node with a text node that happens to have the same ID.
        for f in files:
            for kind in ('pixel', 'text'):
                for token in f[kind]:
                    graph[f[key]].add((kind, token))
                    graph.setdefault((kind, token), set()).add(f[key])
    ids = {}
    count = 0
    for i in original:
        if i in ids:
            continue
        todo = {i}
        while todo:
            j = todo.pop()
            if j not in ids:
                ids[j] = count
                todo.update(graph[j])
        count += 1
    return count, [ids[f[key]] for f in files]


def terms(grades):
    """Work by threshold intervals to check the pointwise gain identity."""
    b, m, x, o, t = (grades[j] for j in (4, 6, 15, 19, 20))
    w, z = max(grades[:9]), max(grades[:18])
    g, u, h, lost = (F(0),) * 4
    breaks = sorted({b, o, w, z})
    for left, right in zip(breaks, breaks[1:]):
        if b < right <= o:
            g += right - left
            if right <= w:
                u += right - left
            elif right <= z:
                h += right - left
            else:
                lost += right - left
    assert g == u + h + lost == max(o-b, 0)
    reverse = max(z-o, 0)
    assert lost-reverse == o-z
    effect = (o-b, o-m, o-x, o-t, lost-reverse, lost-u-h)
    return effect, dict(G=g, L=lost, U_gain=u, X_gain=h, reverse=reverse, B=b, M=m,
                        O=o, X14=x, Hard16=t, C=grades[18], W=w, Z=z)


def box(a, free):
    """Optimize the shared-call contrast using distances on a line.

    With r the best of the other seventeen reuse credits, the last contrast is
    |max(o,b)-r| - |b-r|. It decreases weakly with r. For the lower bound,
    projecting r into the o interval minimizes it at fixed b, then an endpoint
    of the b interval suffices. For the upper bound, exchange b and o and
    reverse the optimization. This also covers intervals wholly below b.
    """
    lo = [0 if f else v for v, f in zip(a, free, strict=True)]
    hi = [1 if f else v for v, f in zip(a, free, strict=True)]
    low, high = [], []
    for p, q, dst in ((lo, hi, low), (hi, lo, high)):
        dst.extend(p[19]-q[i] for i in (4, 6, 15, 20))
        dst.append(p[19]-max(q[:18]))

    def f(o, b, r):
        return abs(max(o, b)-r) - abs(b-r)

    rmin, rmax = (max(x[:4]+x[5:18]) for x in (lo, hi))
    ostar = max(lo[19], min(hi[19], rmax))
    bstar = max(lo[4], min(hi[4], rmin))
    low.append(min(f(ostar, b[4], rmax) for b in (lo, hi)))
    high.append(max(f(o[19], bstar, rmin) for o in (lo, hi)))
    return low, high


def check(a, b, tol=4e-13):
    assert abs(float(a) - float(b)) <= tol, (float(a), float(b))


def panel(scan, export, output, name):
    files = scan[name]
    mp = name == 'long'
    indices = {}
    for kind, sizes in FAMILIES.items():
        n, indices[kind] = groups(files, mp, kind == 'wider')
        assert n == sizes[PANELS.index(name)]
    totals, rows = {}, []
    for j, (f, t) in enumerate(zip(files, export[name], strict=True)):
        assert f['file'] == t['file']
        weight = F(1, scan['denominators'][f['unit']] if mp else len(f['targets']))
        for ans, scores, labels in zip(t['records'], f['scores'], f['targets'], strict=True):
            first, second = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:2]
            assert sorted([first, second]) == ans['ordered'] and first == ans['ordered'][ans['winner']]
            answers = ans['answers']
            assert len(answers) == 21 and all(len(g) == len(labels) > 0 for g in answers)
            # Reproduce the stored binary64 grade of a physical input only
            # after averaging its records. Keep it exact thereafter.
            a = [F(float(np.mean([record[0] for record in entries]))) for entries in answers]
            assert 0 <= min(a) <= max(a) <= 1
            effect, values = terms(a)
            for k, v in zip(MENU, a, strict=True):
                values['level/'+k] = v
            for label, position in (('first_or_cap', 4), ('tie_or_cap', 5)):
                flags = [bool(y[0][3] or y[0][position]) for y in answers]
                lo, hi = box(a, flags)
                for key, v, x, y in zip(TERMS, effect, lo, hi, strict=True):
                    assert x <= v <= y
                    values[label+'/'+key+'/lo'] = x
                    values[label+'/'+key+'/hi'] = y
            for k, v in values.items():
                totals[k] = totals.get(k, F()) + weight * v
            rows.append((j, effect, weight))
    assert len(rows) == (1918 if mp else 475)
    mass = sum(w for j, v, w in rows)
    assert mass == (F(358794655, 1105104) if mp else 121)
    stats = output['scores']['ANLS']
    for k, value in totals.items():
        fields = k.split('/')
        if len(fields) == 3:
            flag, term, end = fields
            ref = output['stress'][flag]['limits'][term][int(end == 'hi')]
        elif len(fields) == 2:
            ref = stats['levels'][fields[1]]
        else:
            ref = stats[k]
        check(value/mass, ref)
    return indices, rows, mass


def centered(index, rows, mass, count):
    """Turn every centered cluster column into integers and a common scale."""
    m = [[F()] * 7 for _ in range(count)]
    for j, effect, w in rows:
        r = m[index[j]]
        for k, v in enumerate((*effect, 1)):
            r[k] += w * v
    centers = [sum(col)/mass for col in zip(*m)]
    assert centers[-1] == 1
    for row in m:
        for i in range(6):
            row[i] -= row[6] * centers[i]
    scales, cols = [], []
    for column in zip(*m):
        den = lcm(*(x.denominator for x in column))
        ints = [int(x*den) for x in column]
        common = gcd(*ints) or 1
        scales.append(F(common, den))
        cols.append([x//common for x in ints])
    assert all(sum(col) == 0 for col in cols[:6])
    return centers[:-1], cols, scales


def limbs(cols):
    """Split each signed integer into chunks whose sampled sums fit int64."""
    matrix, slices = [], []
    for col in cols:
        start = len(matrix)
        bits = max(1, max(abs(x).bit_length() for x in col))
        for shift in range(0, bits, 32):
            mask = (1 << 32) - 1
            matrix.append([(-1 if x < 0 else 1) * ((abs(x) >> shift) & mask) for x in col])
        slices.append(slice(start, len(matrix)))
    mat = np.ascontiguousarray(np.asarray(matrix, np.int64).T)
    assert len(mat)*(1 << 32) < (1 << 63)
    return mat, slices


def samples(rng, cols, scales, draws=100000):
    mat, cuts = limbs(cols)
    n = len(mat)
    out = np.empty((draws, 6), float)
    for start in range(0, draws, 2000):
        k = min(2000, draws - start)
        indices = rng.integers(0, n, (k, n))
        weights = np.zeros((k, n), np.int64)
        np.add.at(weights, (np.arange(k)[:, None], indices), 1)
        assert (weights.sum(axis=1) == n).all()
        chunk = weights @ mat
        sums = []
        for section in cuts:
            total = np.zeros(k, dtype=object)
            for digit in chunk[:, section].T[::-1]:
                total = total*(1 << 32) + digit.astype(object)
            sums.append(total)
        assert (sums[-1] > 0).all()
        for j in range(6):
            factor = scales[j]/scales[6]
            # PyLong true division rounds the exact ratio to binary64.
            out[start:start+k, j] = ((sums[j]*factor.numerator)
                                     / (sums[6]*factor.denominator))
    return out


def family(bank, result, name):
    rng = np.random.Generator(np.random.PCG64(261365))
    assert (result['seed'], result['replicates'], result['order']) == (261365, 100000, 95000)
    estimates, vectors, keys, nonzero = [], [], [], []
    for dataset, n in zip(PANELS, FAMILIES[name], strict=True):
        indices, rows, mass = bank[dataset]
        centers, cols, scales = centered(indices[name], rows, mass, n)
        nonzero.append(sum(x > 0 for x in cols[-1]))
        estimates.extend(centers)
        vectors.extend(samples(rng, cols, scales).T)
        keys.extend(dataset+'.'+t for t in TERMS)
    assert nonzero == result['active'] and tuple(result['groups']) == FAMILIES[name]
    assert set(keys) == set(result['interval'])
    deviations = []
    maxima = np.zeros(100000)
    for v in vectors:
        if min(v) == max(v):
            deviations.append(0.)
            continue
        mean = fsum(v)/100000
        s = sqrt(fsum((v-mean)**2)/99999)
        assert s > 0.
        deviations.append(s)
        np.maximum(maxima, np.abs(v)/s, out=maxima)
    critical = float(sorted(maxima)[94999])
    if not any(deviations):
        assert result['critical'] is None
    else:
        check(critical, result['critical'], 4e-11)
    signs = {}
    for key, value, se in zip(keys, estimates, deviations, strict=True):
        record = result['interval'][key]
        check(value, record['value'])
        check(se, record['se'])
        sign = 0
        if se == 0:
            assert record['low'] is record['high'] is None
        else:
            lo, hi = float(value)-critical*se, float(value)+critical*se
            check(lo, record['low'])
            check(hi, record['high'])
            sign = int(lo > 1e-12) - int(hi < -1e-12)
        assert sign == record['sign']
        signs[key] = sign
    assert result['supported'] == {p: all(signs[p+'.'+t] == 1 for t in TERMS[:3]) for p in PANELS}
    return dict(critical=critical if any(deviations) else None, signs=signs, active=nonzero)


def audit(scan, export, result):
    assert tuple(export['actions']) == MENU
    assert export['physical'] == sha256(json.dumps(scan, sort_keys=True, separators=(',', ':'),
                                                   allow_nan=False).encode()).hexdigest()
    bank = {k: panel(scan, export, result['panels'][k], k) for k in PANELS}
    return {kind: family(bank, result[kind], kind) for kind in FAMILIES}


def main():
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    p = ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    p.add_argument('--data', type=Path, default=DATA)
    args = p.parse_args()
    paths = [args.data/'physical.json.gz', args.data/'fetch-answers.json.gz', args.report]
    raw = [path.read_bytes() for path in paths]
    sources = [json.loads(gzip.decompress(blob)) for blob in raw[:2]]
    checked = audit(*sources, json.loads(raw[2]))
    checked['sha256'] = {path.name: sha256(blob).hexdigest() for path, blob in zip(paths, raw, strict=True)}
    print(json.dumps(checked, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
