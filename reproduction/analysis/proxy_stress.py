"""Two score-independent workload laws for evaluating a shared visual selection."""
from collections import Counter
from pathlib import Path
from math import fsum
from hashlib import sha256
import argparse
import json
import numpy as np

from . import arrival_inputs as data, arrival_stats as stats, arrival_intervals as ci
from . import pairing_range as pairing, pairing_bounds as bounds, proxy_matching as proxy
from .arrival_policy import CELLS, PAGES
from .balanced_policy import check, weight
from .orientation import near

SEEDS = {'double': 261286, 'triple': 261287, 'window': 261288}
LAWS = proxy.LAWS
BASE = ('short', 'balanced', 'widen')
TERMS = ('agree-differ',) + tuple(a+'-'+b for a in LAWS for b in BASE)
NAMES = tuple(c+'.'+k for c in CELLS for k in TERMS)


def draws(panel):
    n = ci.UNITS[panel]
    idx = np.random.default_rng(SEEDS[panel]).integers(n, size=(10000, n))
    return np.stack([np.bincount(r, minlength=n) for r in idx])


def distributions(plan, small, large, pages):
    """Integrate the common pairing before looking up any reader or grade."""
    den, cols = proxy.credit_counts(plan, small, large, pages)
    d, n = len(small), len(small[0])
    solo = (n % 2)/n
    out = {}
    for name in LAWS:
        v = np.zeros((d, n, pages+3))
        v[..., :pages] = np.asarray(cols[name], dtype=float) / den
        out[name] = v
    eye = np.eye(pages+3)
    out['short'] = eye[small]
    out['balanced'] = np.broadcast_to(eye[-2], v.shape)
    mixed = (1-solo)*(eye[-3]+eye[-1])/2 + solo*eye[-2]
    out['widen'] = np.broadcast_to(mixed, v.shape)
    for r in out.values():
        assert r.shape == v.shape and r.min() >= 0
        near(r.sum(axis=2), 1.)
    s = plan['denominator']
    matrices = {k: np.asarray(plan['numerators'][k], dtype=float)/s for k in LAWS}
    for name, a in matrices.items():
        near(a.sum(1), 1-solo)
        near(np.diag(a), 0.)
        near(a, a.T)
        for r in range(d):
            h = eye[large[r]]
            near(out[name][r].sum(0), (1-solo)*h.sum(0)+solo*out['short'][r].sum(0))
            near(out[name][r], solo*out['short'][r] + ((1-solo)*h + a@h)/2)
    partner_bound = np.abs(matrices['agree']-matrices['differ']).sum()/(4*n)
    bound = np.abs(out['agree']-out['differ']).sum()/(2*n*d)
    assert bound <= partner_bound+1.e-12 <= .5+2.e-12
    changed = cols['agree'] != cols['differ']
    assert (changed and plan['varied']) or not changed
    if not changed:
        near(bound, 0.)
    # Disagreement rates condition on a paired request, with its actual partner.
    rates = {}
    for a, name in enumerate(LAWS):
        for label, decisions in [('short', small), ('long', large)]:
            x = np.asarray(decisions)
            diff = x[:, :, None] != x[:, None, :]
            raw = float((diff*matrices[name]).sum()/d)
            rate = raw/(n-n % 2) if n > 1 else 0.
            if label == 'short':
                target = fsum(r['cost'][a] for r in plan['singletons'])
                near(raw, 2*target/(len(plan['singletons'])*d))
            rates[name+'_'+label] = rate
    assert rates['agree_short'] <= rates['differ_short']+1.e-12
    if d == 2 and n == 4:
        # Statistics only. The names below identify matchings after scheduling.
        for name, matrix in matrices.items():
            for label, edges in zip(bounds.FIXED, bounds.PARTITIONS, strict=True):
                p, q = [float(matrix[i, j]) for i, j in edges]
                near(p, q)
                rates[name+'_'+label] = p
            near(sum(rates[name+'_'+k] for k in bounds.FIXED), 1.)
    diagnostics = dict(varied=plan['varied'], changed=changed,
                       partner_bound=float(partner_bound), slot_bound=float(bound), **rates)
    return out, diagnostics


def locked(panel, galleries):
    """Extract just the short slots, freeze every law before using the other fields."""
    d = 2 if panel == 'window' else 1
    order = sorted(galleries, key=lambda g: g['gallery'])
    locks = []
    for start in range(0, len(order), d):
        inputs = [[q['small'] for q in g['questions']] for g in order[start:start+d]]
        plan = proxy.schedule(inputs)
        content = json.dumps([inputs, plan], sort_keys=True, separators=(',', ':'))
        locks.append((inputs, plan, sha256(content.encode()).hexdigest()))
    return locks


def prepare(panel, cases, locks):
    """Construct once, then share identical slot distributions across readers and levels."""
    inputs = []
    for (meta, reads), (source, plan, digest) in zip(cases, locks, strict=True):
        long, short = reads[CELLS[0]][-2:]
        assert all(x[-2:] == (long, short) for x in reads.values())
        assert source == short
        prob, info = distributions(plan, short, long, PAGES[panel])
        inputs.append((meta, reads, plan, prob, info, digest))
    return inputs


def grade(x, prob, info):
    """Combine coefficients for each call before taking any adverse endpoint."""
    assert x.shape[:-1] == prob['agree'].shape
    d, n, _ = x.shape[:-1]
    levels = {k: float((v*x[..., 0]).sum()/(n*d)) for k, v in prob.items()}
    values = []
    for name in TERMS:
        left, right = name.split('-')
        difference = prob[left]-prob[right]
        terms = weight(difference, x)
        g = terms.sum(axis=(0, 1, 2))/(n*d)
        near(g[0], levels[left]-levels[right])
        if name == 'agree-differ':
            assert np.max(np.abs(g)) <= info['slot_bound']+1.e-12
        values.append(g)
    return levels, check(np.stack(values))


def explanation(x, long, info, levels):
    """Constructed panel only. Quantify the source and residual terms after scoring."""
    assert x.shape[:2] == (2, 4)
    named = {}
    for name, part in zip(bounds.FIXED, bounds.PARTITIONS, strict=True):
        terms = [x[r, i, long[r][j], 0] for r in range(2) for pair in part
                 for i in pair for j in pair]
        named[name] = fsum(terms)/16
    for law in LAWS:
        near(levels[law], fsum(named[k]*info[law+'_'+k] for k in bounds.FIXED))
    h, p, q = [info['agree_'+k]-info['differ_'+k] for k in bounds.FIXED]
    one = h*(named['H']-(named['M1']+named['M2'])/2)
    two = (p-q)*(named['M1']-named['M2'])/2
    near(one+two, levels['agree']-levels['differ'])
    return dict(source_term=one, mixed_term=two)


def charges(read, prob, n, pages):
    _, lengths, selector, prompt, _, _ = read
    d = len(lengths)
    assert d in (1, 2) and lengths.shape == (d, n, pages+3)
    solo = n % 2
    fees = {}
    for name, v in prob.items():
        charged = float((v*np.array([384]*pages+[384, 576, 768])).sum()/d)
        short = n if name == 'short' else solo if name in LAWS else 0
        long = n//2 if name in LAWS else 0
        cost = short*192+long*384
        near(charged+cost, 576*n)
        fee = dict(inputs=n, visual=576*n, reader_visual=round(charged), selector_visual=cost,
                   selector_calls=short+long, selector_rows=(short+long)*pages,
                   long_calls=long, short_calls=short, reader_text=float(prompt.sum()/d),
                   selector_text=float(selector.mean()*(short+long)), generated=float((lengths*v).sum()/d))
        if name in LAWS:
            fee.update(setup_visual=192*n, setup_calls=n, setup_rows=n*pages,
                       setup_text=float(selector.sum()/d), reused_short=solo,
                       with_setup_visual=768*n-192*solo,
                       with_setup_calls=n+long, with_setup_rows=(n+long)*pages,
                       with_setup_text=float(selector.mean()*(n+long)))
            near(fee['visual']+fee['setup_visual']-192*solo, fee['with_setup_visual'])
        fees[name] = fee
    for name, val in fees['agree'].items():
        if name != 'generated':
            near(val, fees['differ'][name])
    return fees


def conclusions(scores, cell):
    def direction(term):
        return scores[cell+'.'+term]['direction']
    return {base: dict(predicted=direction('agree-differ') == 'positive'
                                and direction('agree-'+base) == 'positive'
                                and direction('differ-'+base) == 'negative',
                       opposite=direction('agree-differ') == 'negative'
                                and direction('agree-'+base) == 'negative'
                                and direction('differ-'+base) == 'positive')
            for base in BASE}

def describe(panel, inputs):
    cases = []
    for meta, _, plan, _, fields, digest in inputs:
        n = meta['n']
        if n < 2:
            continue
        counts = [{k: row[k] for k in ('singleton', 'cost', 'count')} for row in plan['singletons']]
        record = dict(**meta, law_sha256=digest, optima=counts, diagnostics=fields)
        if panel == 'window':
            law = plan['numerators']
            s = plan['denominator']
            agrees = law['agree'][0][1] == s
            mixes = 2*law['differ'][0][2] == 2*law['differ'][0][3] == s
            uniform = all(3*law[key][0][i] == s for key in LAWS for i in (1, 2, 3))
            record['pattern'] = ('same_H_M' if agrees and mixes else 'uniform' if uniform else 'other')
            assert uniform == (not fields['varied'])
        cases.append(record)
    weights = [v['mass'] for v in cases]
    pairing = [v['mass']*(1-(v['n']%2)/v['n']) for v in cases]
    fields = [v['diagnostics'] for v in cases]
    summary = stats.average(fields, weights)
    conditional = stats.average([{k: v for k, v in t.items() if k.endswith(('_short', '_long'))}
                                 for t in fields], pairing)
    counts = {k: sum(v[k] for v in fields) for k in ('varied', 'changed')}
    assert counts['changed'] <= counts['varied'] <= len(cases)
    patterns = dict(Counter(v['pattern'] for v in cases)) if panel == 'window' else {}
    return dict(eligible=len(cases), counts=counts, weighted=summary, conditional=conditional,
                pair_patterns=patterns, cases=cases)


def scale_prices(inputs, c, pages, denom):
    # Raw totals count both orders physically. Weighted rates average first within a display.
    actual = {k: Counter() for k in (*LAWS, *BASE)}
    weighted = {k: Counter() for k in actual}
    for meta, reads, _, prob, _, _ in inputs:
        n = meta['n']
        if n < 2:
            continue
        d = len(meta['galleries'])
        for key, row in charges(reads[c], prob, n, pages).items():
            actual[key].update({k: v*d for k, v in row.items()})
            weighted[key].update({k: v*meta['mass']/n for k, v in row.items()})
            if d == 2 and key in LAWS:
                assert row['visual']*d == 4608 and row['with_setup_visual']*d == 6144
    rates = {k: {t: float(v/denom) for t, v in row.items()} for k, row in weighted.items()}
    for row in rates.values():
        near(row['visual'], 576.)
        near(row['inputs'], 1.)
    return dict(raw={k: dict(v) for k, v in actual.items()}, weighted=rates)


def aggregate(panel, inputs, w, counts, metric):
    assert len(set(NAMES)) == len(NAMES) == 42
    cols = np.zeros((len(w), 42, 5))
    scores, local = {}, {}
    for j, c in enumerate(CELLS):
        records, mass = [], []
        signed = Counter()
        for meta, reads, _, prob, info, _ in inputs:
            if meta['n'] < 2:
                continue
            x = reads[c][0][metric]
            long, short = reads[c][-2:]
            levels, bands = grade(x, prob, info)
            endpoints, _, _ = bounds.solve(x[..., 0], long, short)
            for name in BASE:
                near(levels[name], endpoints[name])
            for name in LAWS:
                assert endpoints['lower']-1.e-12 <= levels[name] <= endpoints['upper']+1.e-12
                levels[name+'_uniform'] = levels[name]-endpoints['uniform']
            levels.update({k: endpoints[k] for k in ('lower', 'uniform', 'upper')})
            if panel == 'window':
                levels.update(explanation(x, long, info, levels))
            records.append(levels)
            mass.append(meta['mass'])
            cols[meta['group'], 7*j:7*(j+1)] += meta['mass']*bands
            key = 'positive' if bands[0, 0] > 1.e-12 else 'negative' if bands[0, 0] < -1.e-12 else 'zero'
            signed[key] += 1
        near(fsum(mass), w.sum())
        scores[c] = stats.average(records, mass)
        local[c] = {k: signed[k] for k in ('positive', 'negative', 'zero')}
    inference = ci.analyze(cols, w, counts, NAMES, SEEDS[panel])
    assert inference['planned'] == len(NAMES) and inference['draws'] == 10000
    for c in CELLS:
        for term in TERMS:
            left, right = term.split('-')
            record = inference['scores'][c+'.'+term]
            near(record['est'], scores[c][left]-scores[c][right])
            idx = NAMES.index(c+'.'+term)
            nz = np.abs(cols[:, idx, 0]) > 1.e-12*w
            record.update(nonzero_units=int(nz.sum()), nonzero_mass=float(w[nz].sum()/w.sum()))
        if panel == 'window':
            near(scores[c]['source_term']+scores[c]['mixed_term'], scores[c]['agree']-scores[c]['differ'])
    inference['decisions'] = {c: conclusions(inference['scores'], c) for c in CELLS}
    return dict(eligible=scores, gallery_signs=local, inference=inference)


def report(panel, galleries):
    if not __debug__:
        raise RuntimeError('enable assertions')
    if panel not in SEEDS:
        raise ValueError('unknown cohort')
    locks = locked(panel, galleries)
    weights, design = stats.cohort(panel, galleries)
    inputs = prepare(panel, pairing.cases(panel, galleries), locks)
    counts = draws(panel)
    info = describe(panel, inputs)
    fees = {c: scale_prices(inputs, c, PAGES[panel], weights.sum()) for c in CELLS}
    tables = {key: aggregate(panel, inputs, weights, counts, i) for i, key in enumerate(stats.METRICS)}
    for c in CELLS:
        for row in fees[c]['raw'].values():
            assert row['inputs'] == design['eligible_inputs']
    return dict(panel=panel, primary=stats.METRICS[0], design=design, work=info, charges=fees, panels=tables)


def rebuild(panel, root=data.DATA):
    views, _ = data.read(panel, root)
    return report(panel, views)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=SEEDS)
    parser.add_argument('--data', type=Path, default=data.DATA)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    obj = rebuild(args.panel, args.data)
    with args.out.open('x') as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write('\n')

