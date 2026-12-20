"""Fixed natural exchange, width and paired-arrival analyses on anonymous displays."""
from collections import Counter, defaultdict
from math import fsum
import numpy as np
from . import arrival_policy as p, arrival_intervals as ci, balanced_inputs
from .orientation import near

METRICS = ('default.score', 'default.exact', 'literal.score', 'literal.exact')
HIST = {'double': balanced_inputs.SIZES, 'window': {4: 238},
        'triple': {1: 10, 2: 11, 3: 12, 4: 15, 5: 11, 6: 6, 7: 6, 8: 3, 9: 3, 10: 1, 11: 2}}
# Displays, distinct requests, contributing units, eligible displays, eligible requests, reads/reader.
EXPECTED = {'double': (184, 831, 160, 166, 813, 5817), 'triple': (80, 344, 70, 70, 334, 4264),
            'window': (238, 952, 119, 238, 952, 7616)}


def cohort(panel, galleries):
    """Freeze the denominator before scores. Counts include both orders in the paired study."""
    units = ci.UNITS[panel]
    displays, inputs, contributing, repeated, eligible, _ = EXPECTED[panel]
    assert len(galleries) == displays
    assert all(type(g[k]) is int for g in galleries for k in ('group', 'gallery', 'display'))
    assert sorted(g['gallery'] for g in galleries) == list(range(displays))
    totals = Counter()
    sizes = Counter()
    multiplicities = Counter()
    for g in galleries:
        group = g['group']
        n = len(g['questions'])
        totals[group] += n
        sizes[n] += 1
        multiplicities.update(len(q['targets']) for q in g['questions'])
        if panel == 'window':
            assert g['display'] in (0, 1) and g['gallery'] == 2*group+g['display']
            assert g['collision'] is None and not g['outside'] and not g['outside_text']
        else:
            assert g['display'] == 0 and g['collision'] == galleries[0]['collision']
            assert len(g['outside']) == len(g['outside_text']) == 32
    assert set(totals) == set(range(units)) and sum(totals.values()) == inputs
    assert sizes == HIST[panel]
    repeats = {'double': 3, 'triple': 2, 'window': 0}[panel]
    assert multiplicities == Counter({1: inputs-repeats, 2: repeats})
    references = inputs+repeats
    mass = np.zeros(units)
    weights = np.zeros(units)
    for g in galleries:
        n, group, w = len(g['questions']), g['group'], g['mass']
        assert type(w) in (float, int) and w > 0
        near(w, n/totals[group])
        mass[group] += w
        if n >= 2:
            weights[group] += w
    near(mass, 1.)
    assert np.count_nonzero(weights) == contributing and displays-sizes[1] == repeated
    assert inputs-sizes[1] == eligible
    design = dict(groups=units, galleries=displays, inputs=inputs, references=references, duplicates=repeats,
                  eligible_groups=contributing, eligible_galleries=repeated, eligible_inputs=eligible,
                  mass=float(weights.mean()), histogram={str(k): v for k, v in sorted(sizes.items())},
                  collision=galleries[0]['collision'])
    return weights, design


def boxes(rows):
    """Exact agreement per reference, then one mean and one uncertainty variable per call."""
    assert rows and all(len(r) == len(balanced_inputs.CALL) for r in rows)
    for r in rows:
        balanced_inputs.graded(r)
        assert r[2:] == rows[0][2:]
    means = []
    for j in (0, 1):
        means.extend([fsum(r[j] for r in rows)/len(rows), sum(r[j] == 1 for r in rows)/len(rows)])
    z = np.repeat(np.asarray(means)[:, None], 5, axis=1)
    cap, first, any_tie = rows[0][3:6]
    if cap or first:
        z[:, 1:3] = (0., 1.)
    if cap or any_tie:
        z[:, 3:] = (0., 1.)
    return z


def records(panel, gallery, reader, meta):
    """Load both menus once, counting shared balanced and dense executions once."""
    questions = gallery['questions']
    n = len(questions)
    menus = {k: p.arms(panel, n, k) for k in p.MENUS}
    arms = tuple(dict.fromkeys(menus['ratio']+menus['one']))
    grades = np.empty((len(METRICS), n, len(arms), 5))
    lengths = np.empty((n, len(arms)), dtype=int)
    text = []
    for i, q in enumerate(questions):
        r = q['readers'][reader]
        text.append(r['reader_text'])
        ids = set(r['calls'])
        assert ids >= set(arms)
        if panel != 'double':
            assert ids == set(arms)
        meta['ignored_calls'] += len(ids)-len(arms)
        for j, arm in enumerate(arms):
            rows = r['calls'][arm]
            assert len(rows) == len(q['targets'])
            grades[:, i, j] = boxes(rows)
            lengths[i, j] = rows[0][2]
            v = balanced_inputs.diagnostic(rows[0])
            v.update(reader_text=text[-1], reader_visual=p.visual(arm, panel, reader))
            meta['physical'].update(v)
            meta['by_action'].setdefault(arm, Counter()).update(v)
            meta['references'].update(rows=len(rows), half=sum(a[0] == .5 for a in rows),
                                      reserved_change=sum(a[0] != a[1] for a in rows),
                                      mixed_score=int(len({a[0] for a in rows}) > 1),
                                      mixed_literal=int(len({a[1] for a in rows}) > 1),
                                      mixed_exact=int(len({a[0] == 1 for a in rows}) > 1),
                                      mixed_literal_exact=int(len({a[1] == 1 for a in rows}) > 1))
    result = {}
    for key, columns in menus.items():
        idx = [arms.index(arm) for arm in columns]
        result[key] = (grades[:, :, idx, :], lengths[:, idx])
    return text, result


def selection(panel, g, prob):
    """Offline annotations enter here only. Average labels within distinct inputs."""
    m = p.PAGES[panel]
    questions = g['questions']
    n = len(questions)
    labels = [q['targets'] for q in questions]
    assert all(t and all(type(j) is int and 0 <= j < m for j in t) for t in labels)
    target = np.stack([np.bincount(t, minlength=m)/len(t) for t in labels])
    ambiguous = target.max(1) < 1
    stats = dict(duplicate=sum(len(t) > 1 for t in labels)/n, mixed_target=float(ambiguous.mean()),
                 small_large=float((prob['C']*prob['short']).sum()/n))
    for j in range(m):
        stats['target_slot'+str(j)] = float(target[:, j].mean())
    for key in ('C', 'short', 'O', 'S', 'X', 'H', 'M', 'M1', 'M2', 'Z',
                'share', 'U', 'U31', 'plurality', 'plurality31'):
        if key not in prob:
            continue
        v = prob[key][:, :m]
        stats[key+'_accuracy'] = float((target*v).sum()/n)
        stats[key+'_agreement'] = float((prob['C'][:, :m]*v).sum()/n)
        for j in range(m):
            stats[key+'_slot'+str(j)] = float(v[:, j].mean())
    if n >= 2:
        i, j = np.triu_indices(n, 1)
        mixed = ambiguous[i] | ambiguous[j]
        same = target.argmax(1)[i] == target.argmax(1)[j]
        stats.update(pair_same=float((same & ~mixed).mean()), pair_different=float((~same & ~mixed).mean()),
                     pair_ambiguous=float(mixed.mean()), pair_label_agreement=float((target[i]*target[j]).sum()/len(i)))
        for key in ('small', 'large'):
            chosen = np.array([q[key] for q in questions])
            stats[key+'_dissent'] = float((chosen[i] != chosen[j]).mean())
            stats[key+'_mixed'] = float(chosen.min() != chosen.max())
            stats[key+'_minority'] = float(1-np.bincount(chosen).max()/n)
        near(stats['O_agreement'], 1-stats['large_dissent'])
        if panel == 'window':
            near(stats['H_accuracy']-stats['M_accuracy'], (stats['S_accuracy']-stats['X_accuracy'])/2)
    return stats


def average(rows, weights):
    """Weighted mean over the specified scope. O and pair statistics exclude singleton scopes."""
    common = set.intersection(*(set(t) for t in rows))
    denom = fsum(weights)
    assert common and len(rows) == len(weights) and denom > 0
    return {k: fsum(w*t[k] for w, t in zip(weights, rows, strict=True))/denom for k in rows[0] if k in common}


def scopes(panel, galleries):
    groups = dict(full=[], eligible=[])
    for i, g in enumerate(galleries):
        groups['full'].append(i)
        tag = 'eligible' if len(g['questions']) >= 2 else 'singleton'
        groups.setdefault(tag, []).append(i)
        if panel == 'window':
            groups.setdefault('display'+str(g['display']), []).append(i)
    return {k: (idx, [galleries[i]['mass'] for i in idx]) for k, idx in groups.items()}


def design_row(panel, g, prob, selectors):
    n = len(g['questions'])
    m = p.PAGES[panel]
    row = dict(group=g['group'], gallery=g['gallery'], display=g['display'], mass=g['mass'], inputs=n,
               references=sum(len(q['targets']) for q in g['questions']),
               duplicates=[dict(index=i, targets=list(q['targets'])) for i, q in enumerate(g['questions'])
                           if len(q['targets']) > 1])
    for key in ('small', 'large'):
        row[key] = np.bincount([q[key] for q in g['questions']], minlength=m).tolist()
    tokens = sum(q['selector_text'] for q in g['questions'])
    for key, width, calls, length in (('small', 192, n, tokens), ('large', 384, n, tokens),
                                      ('outside', 384, len(g['outside']), sum(g['outside_text']))):
        selectors[key].update(calls=calls, selector_rows=m*calls, selector_visual=width*calls, selector_text=length)
    row.update(selector_text=tokens, matched=2304 if panel == 'window' else 384*(n+1))
    if panel != 'window':
        freq = np.bincount(g['outside'], minlength=m)
        row.update(outside=freq.tolist(), outside_text=sum(g['outside_text']),
                   collision_slot=g['outside'][g['collision']], plurality=int(freq.argmax()),
                   plurality_tie=int((freq == freq.max()).sum() > 1),
                   plurality31=int(prob['plurality31'][0].argmax()))
    if panel == 'triple':
        row.update(spread=list(p.spread(n)), widths=[384+3*j for j in p.increments(n)])
    return row


def fractions(panel):
    """Map retained sites on a single page to their fraction of the native grid."""
    m = p.PAGES[panel]
    sites = {0, 48//(m-1), 336, 384}
    for n in HIST[panel]:
        sites.update(int(k[1:])//m for k in p.columns(panel, n) if k.startswith('b'))
    result = {'selector': {str(k//m): (k//m)/768 for k in (192, 384)}}
    for reader in p.READERS:
        base = 405 if reader == 's' else 768
        values = sites if panel == 'double' else sites | {base}
        assert max(values) <= base
        result[reader] = {str(k): k/base for k in sorted(values)}
    return result


def prepare(panel, galleries):
    weights, design = cohort(panel, galleries)
    parts = scopes(panel, galleries)
    selectors = {k: Counter() for k in ('small', 'large', 'outside')}
    readers = {k: dict(physical=Counter(), by_action={}, references=Counter(), ignored_calls=0) for k in p.READERS}
    items, choices, logs = [], [], []
    for g in galleries:
        q = g['questions']
        small, large = ([x[k] for x in q] for k in ('small', 'large'))
        prob = p.probabilities(panel, small, large, g['outside'], g['collision'])
        choices.append(selection(panel, g, prob))
        logs.append(design_row(panel, g, prob, selectors))
        cells = {k: records(panel, g, k, readers[k]) for k in p.READERS}
        items.append(dict(group=g['group'], gallery=g['gallery'], display=g['display'], mass=g['mass'], n=len(q),
                          prob=prob, net=p.coefficients(panel, prob), readers=cells, collision=g['collision'],
                          external=g['outside_text'], selector=[x['selector_text'] for x in q]))
    for meta in readers.values():
        assert meta['physical']['calls'] == EXPECTED[panel][-1]
    summary = {k: average([choices[i] for i in idx], w) for k, (idx, w) in parts.items()}
    if panel == 'window':
        ordered = sorted(galleries, key=lambda g: g['gallery'])
        # The same question indices remain paired; source slots exchange when the order flips.
        pairs = [(x, y) for a, b in zip(ordered[::2], ordered[1::2], strict=True)
                 for x, y in zip(a['questions'], b['questions'], strict=True)]
        assert len(pairs) == 476
        summary['order'] = {k+'_source_stable': sum(x[k] != y[k] for x, y in pairs)/len(pairs)
                            for k in ('small', 'large')}
    design.update(displays=logs, selectors=selectors, selection=summary, fractions=fractions(panel))
    return items, weights, parts, design, readers


def ledger(raw, weighted, prices, mass, n):
    for key, row in prices.items():
        raw.setdefault(key, Counter()).update(row)
        weighted.setdefault(key, Counter()).update({k: mass*v/n for k, v in row.items()})


def charges(panel, total, weighted, denom):
    _, _, _, displays, inputs, _ = EXPECTED[panel]
    def divide(rows, value):
        return {c: {k: {t: v/value for t, v in row.items()} for k, row in table.items()}
                for c, table in rows.items()}
    result = dict(raw=total, weighted=divide(weighted, denom), per_input=divide(total, inputs))
    for cell, table in total.items():
        assert all(r['requests'] == inputs for r in table.values())
        near([r['requests'] for r in result['weighted'][cell].values()], 1.)
        assert table['C']['visual'] == table['O']['visual'] == table['wide']['visual'] == 768*inputs
        assert table['base']['visual'] == table['Z']['visual'] == 384*inputs
        assert table['short']['visual'] == table['b576']['visual'] == 576*inputs
        if panel == 'window':
            assert table['H']['visual'] == table['M']['visual'] == 2304*displays
            assert table['H']['selector_text'] == table['M']['selector_text']
        else:
            assert table['share']['visual'] == 384*(inputs+displays)
            assert table['U']['visual'] == table['U31']['visual'] == table['C']['visual']
            assert table['plurality']['visual'] == 384*(inputs+32*displays)
    return result


def verify(panel, levels, result):
    """Reconcile aggregate contrasts with the independently accumulated levels."""
    for c, row in levels.items():
        formulas = ({**p.PAIRING, **p.WINDOW_EXTRA} if panel == 'window' else {**p.EXCHANGE, **p.EXTERNAL})
        if panel == 'triple':
            formulas.update({k: ('share', k) for k in p.POLICIES})
        for key, args in formulas.items():
            point = sum(row[a]-row[b] for a, b in zip(args[::2], args[1::2], strict=True))
            label = c+'.'+key
            if label in result['descriptive']:
                near(result['descriptive'][label]['est'], point)
            else:
                family = next(f for f, terms in p.families(panel).items() if key in terms)
                near(result[family]['scores'][label]['est'], point)


def aggregate(panel, items, weights, parts, counts, metric):
    names = ci.labels(panel)
    indices = {label: (family, j) for family, cols in names.items() for j, label in enumerate(cols)}
    numerators = {f: np.zeros((len(weights), len(cols), 5)) for f, cols in names.items()}
    if panel == 'window':
        displays = np.full((len(weights), 2, len(names['pairing'])), np.nan)
    extras = defaultdict(lambda: np.zeros(5))
    raw, weighted = ({c: {} for c in p.CELLS} for _ in range(2))
    levels = {c: [] for c in p.CELLS}
    schedules = []
    for g in items:
        n, unit, mass = g['n'], g['group'], g['mass']
        for reader, (text, cells) in g['readers'].items():
            prob, bands = g['prob'], None
            if panel == 'triple':
                balanced = cells['ratio'][0][metric, :, 3:-1]
                assert np.array_equal(balanced, cells['one'][0][metric, :, 3:-1])
                program, bands = p.ceilings(balanced)
                prob = p.with_paths(prob, program)
                schedules.append(dict(gallery=g['gallery'], group=unit, inputs=n, reader=reader, **program))
            for menu, (data, lengths) in cells.items():
                cell = reader+'.'+menu
                values, effects = p.evaluate(panel, prob, g['net'], data[metric], bands)
                levels[cell].append(values)
                if n == 1:
                    continue
                fees = p.prices(panel, reader, prob, g['selector'], g['external'], g['collision'], text, lengths)
                if panel == 'triple':
                    for key in ('P', 'F'):
                        assert fees[key]['visual'] == program[key]['cap']['sites']
                ledger(raw[cell], weighted[cell], fees, mass, n)
                for key, row in effects.items():
                    label = cell+'.'+key
                    if label in indices:
                        f, j = indices[label]
                        numerators[f][unit, j] += mass*row
                        if panel == 'window':
                            displays[unit, g['display'], j] = row[0]
                    else:
                        extras[label] += mass*row
    denom = float(weights.sum())
    result = {scope: {c: average([rows[i] for i in idx], w) for c, rows in levels.items()}
              for scope, (idx, w) in parts.items()}
    result.update(descriptive={label: ci.bounds(row/denom) for label, row in extras.items()},
                  charges=charges(panel, raw, weighted, denom))
    if panel == 'triple':
        assert len(schedules) == 240
        result['schedules'] = schedules
    for f, matrix in numerators.items():
        family = ci.analyze(matrix, weights, counts, names[f], ci.SEEDS[panel])
        family['decisions'] = ci.decisions(f, family)
        if f == 'pairing':
            ci.display_check(family, displays)
        result[f] = family
    verify(panel, result['eligible'], result)
    return result


def report(panel, galleries):
    """The production entry point always checks the entire cohort and all three readers."""
    if not __debug__:
        raise RuntimeError('assertions required')
    if panel not in p.PAGES:
        raise ValueError('unknown arrival panel')
    items, weights, parts, design, metadata = prepare(panel, galleries)
    counts = ci.draws(panel)
    panels = {name: aggregate(panel, items, weights, parts, counts, j) for j, name in enumerate(METRICS)}
    return dict(panel=panel, primary=METRICS[0], design=design, metadata=metadata, panels=panels)
