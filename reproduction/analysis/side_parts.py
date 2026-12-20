"""Additive contributions of preview hits and misses to unselected-source increments."""
import argparse
from collections import Counter
import json
from math import isclose
from statistics import fmean
from . import sides

PARTS = ('all', 'hit', 'miss')
TERMS = tuple(mode+'.other_'+level for mode in sides.MASS
              for level in ('low', 'high', 'mean')) + ('change.other',)
MEASURES = tuple(term+'.'+part for term in TERMS for part in PARTS)


def split(source, field):
    """Zero-fill before averaging. Each group always has the original denominator."""
    rows = source['examples']
    sizes = Counter(r['group'] for r in rows)
    assert set(sizes) == set(range(source['groups']))
    def groups():
        return {k:[0.] * len(sizes) for k in MEASURES}
    estimates = groups()
    weights = Counter()
    count = Counter()
    bounds = {}
    for row in rows:
        g = row['group']
        d = row['slot']
        part = 'hit' if d == row['annotated'] else 'miss'
        weight = 1. / sizes[g]
        effects = sides.row_effects(row, field)
        for which in ('all', part):
            weights[which] += weight / len(sizes)
            count[which] += 1
            for term in TERMS:
                estimates[term+'.'+which][g] += effects[term]*weight

        for j, mode in enumerate(sides.MASS):
            high = 12 + 2*d + j
            old = 4 + 2*d + j
            def limits(k):
                return (0., 1.) if row['cap'][k] or row['tie'][k] else (row[field][k],)*2
            l, u = limits(high)
            a, b = limits(old)
            for which in PARTS:
                name = mode+'.other_high.'+which
                out = bounds.setdefault(name, [0., 0.])
                if which in ('all', part):
                    out[0] += (l-b)*weight/len(sizes)
                    out[1] += (u-a)*weight/len(sizes)
    expected = sides.grouped(source, field)[0]
    for term in TERMS:
        for (val, hit, miss, marginal) in zip(*(estimates[term+'.'+k] for k in PARTS),
                                               expected[term], strict=True):
            assert isclose(val, hit+miss, abs_tol=1e-12)
            assert isclose(val, marginal, abs_tol=1e-12)
    for name, (low, high) in bounds.items():
        assert low-1e-12 <= fmean(estimates[name]) <= high+1e-12
    assert isclose(weights['all'], 1.) and isclose(weights['hit']+weights['miss'], 1.)
    return estimates, {'records':{k:count[k] for k in PARTS},
                       'weight':{k:weights[k] for k in PARTS},
                       'flag_bounds':bounds}


def analyze(model, field, precision=False):
    import numpy as np
    from .panels import intervals, resample
    means, names, draws, info = [], [], [], {}
    blocks = []
    seeds = np.random.SeedSequence(261216).spawn(3)
    for code, task, seed in zip('hcd', sides.DOMAINS, seeds, strict=True):
        item = sides.read(sides.DATA/f'sd{code}eval{model}.json.gz')
        assert not item['smoke'] and item['dataset'] == task
        cols, info[task] = split(item, field)
        mat = np.column_stack([cols[name] for name in MEASURES])
        names.extend(task+'.'+name for name in MEASURES)
        means.extend(mat.mean(axis=0))
        blocks.append(mat)
        draws.append(resample(mat, np.random.default_rng(seed)))
    assert len(names) == 63
    joint = intervals(np.asarray(means), np.hstack(draws), names)
    out = dict(tasks=info, joint=joint)
    if precision:
        from .priced_precision import exact_sd, maxima, DRAWS
        crit = float(np.quantile(maxima(blocks, 261216, DRAWS), 0.95))
        scale = np.concatenate([exact_sd(block) for block in blocks])
        scores = {}
        changes = []
        for name, est, sd in zip(names, means, scale, strict=True):
            scores[name] = dict(est=float(est), se=float(sd))
            if sd > 1e-12:
                for key, val in [('sim_lo', est-crit*sd), ('sim_hi', est+crit*sd)]:
                    scores[name][key] = float(val)
                    if np.sign(val) != np.sign(joint['scores'][name][key]):
                        changes.append([name, key])
        out['precision'] = dict(critical=crit, draws=DRAWS, scores=scores, changes=changes)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=int, choices=(3, 7), required=True)
    p.add_argument('--exact', action='store_true')
    p.add_argument('--json', action='store_true')
    p.add_argument('--precision', action='store_true',
                   help='Check the interval signs using a million draws with exact bootstrap scales')
    a = p.parse_args()
    out = analyze(a.model, 'exact' if a.exact else 'score', a.precision)
    if a.json:
        print(json.dumps(out, allow_nan=False))
        return
    if a.precision:
        print('Additional critical value', out['precision']['critical'],
              'changes to signs', out['precision']['changes'])
    print('Contributions in points of the full grade')
    for domain, meta in out['tasks'].items():
        print(domain, 'counts', meta['records'], 'weights', meta['weight'])
        for name, span in meta['flag_bounds'].items():
            print('Flag bounds', name, *(round(x*100,3) for x in span))
    for name, v in out['joint']['scores'].items():
        print(name, *(round(v[k]*100,3) if k in v else None for k in ('est','sim_lo','sim_hi')))


if __name__ == '__main__':
    main()
