"""Linked transitions, replacement checks and agreement of crossed histories.

No new significance tests. All effects are grade counts and all subsets use the
recorded routing choice or its complement, specified before grading.
"""
import argparse
import json
import numpy as np
from .history_panel import Panel, WIDTHS, BASIC, N, GRADES, DATA
from .history_paths import HISTORY, size, count
from pathlib import Path

DIRECTIONS = {'predicted': False, 'reversed': True}
SWITCH = {'forward': (1, 2), 'reverse': (2, 1)}
REPLACEMENTS = ('intact', 'copy', 'rotate', 'alt', 'hide', 'compact', 'fresh')


def code(m, c):
    return 2 * np.asarray(m, dtype=np.int64) + c


def cross_counts(a, b, mask, states):
    assert a.shape == b.shape == mask.shape == (N,) and mask.dtype == bool
    assert np.all((a >= 0) & (a < states) & (b >= 0) & (b < states))
    idx = a[mask] * states + b[mask]
    hist = np.bincount(idx, minlength=states ** 2).reshape(states, states)
    assert hist.sum() == count(mask)
    return hist


def counts(mask, clear):
    return {'observed': size(mask), 'clear': size(mask & clear)}


def joint(p, grade, opposite, prefix=''):
    x = {(k, a): p.get(grade, k, a, prefix, opposite) for k in WIDTHS for a in BASIC}
    flags = {(k, a): p.flagged(k, a, prefix, opposite) for k in WIDTHS for a in BASIC}
    g = tuple((x[k, 'U0'] == 0) & (x[k, 'V1'] == 1) for k in WIDTHS)
    assert np.array_equal(g[0] & g[1], p.membership(grade, prefix, opposite)['both'])
    state = tuple(code(x[k, 'U1'], x[k, 'V0']) for k in WIDTHS)
    clear = ~np.logical_or.reduce(list(flags.values()))
    gclear = ~np.logical_or.reduce([flags[k, a] for k in WIDTHS for a in ('U0', 'V1')])
    mclear = ~np.logical_or.reduce([flags[k, a] for k in WIDTHS for a in ('U1', 'V0')])
    special = {}
    for label, target in SWITCH.items():
        # Each target fixes all eight distinct grades in this request.
        conditions = {(k, a): x[k, a] == v for k, s in zip(WIDTHS, target, strict=True)
                      for a, v in zip(BASIC, (0, s // 2, s % 2, 1), strict=True)}
        observed = np.logical_and.reduce(list(conditions.values()))
        possible = np.logical_and.reduce([v | flags[t] for t, v in conditions.items()])
        forced = np.logical_and.reduce([v & ~flags[t] for t, v in conditions.items()])
        assert np.array_equal(observed, g[0] & g[1] & (state[0] == target[0]) & (state[1] == target[1]))
        assert np.array_equal(forced, observed & clear) and not np.any(observed & ~possible)
        special[label] = (observed, forced, possible)
    return dict(g=g, state=state, gclear=gclear, mclear=mclear, special=special)


def anchored(measured, anchor):
    a, b = measured['state']
    first, last = anchor['g']
    common = first & last
    matrix = cross_counts(a, b, common, 4)
    clear = measured['mclear'] & anchor['gclear']
    d = np.array([0, -1, 1, 0], np.int64)
    change = int((matrix * (d[None, :] - d[:, None])).sum())
    low, high = int(d[a][first].sum()), int(d[b][last].sum())
    leave = int(-d[a][first & ~last].sum())
    enter = int(d[b][last & ~first].sum())
    assert high - low == enter + leave + change
    assert change == int((d[b] - d[a])[common].sum())
    return dict(low=low, high=high, common=size(common), matrix=matrix.tolist(),
                clear_matrix=cross_counts(a, b, common & clear, 4).tolist(),
                signed_change=change, departures=leave, entrants=enter)


def persistence(records):
    out = {}
    for direction in SWITCH:
        chosen = {name: data['special'][direction] for name, data in records.items()}
        entries = {}
        for name, (hit, lo, hi) in chosen.items():
            entries[name] = dict(observed=size(hit), minimum=size(lo), maximum=size(hi))
        joined = {}
        for a, (old, old_clear, _) in chosen.items():
            for b, (new, new_clear, _) in chosen.items():
                if a == b:
                    continue
                same = records[b]['g'][0] & records[b]['g'][1]
                joined[a + '.' + b] = dict(
                    disappear_from_gains=size(old & ~same), stay_but_change=size(old & same & ~new),
                    retained=size(old & new), retained_clear=size(old_clear & new_clear))
                assert count(old) == count(old & ~same) + count(old & same & ~new) + count(old & new)
        patterns = sum((1 << i) * triple[0] for i, triple in enumerate(chosen.values()))
        out[direction] = dict(marginals=entries, overlap=joined,
                              code_counts=np.bincount(patterns, minlength=8).tolist())
    return out


def differences(p, grade, flip, mask, clean, k, a, b):
    def values(field, arm):
        return p.get(field, k, arm, opposite=flip)
    text = values('text', a) != values('text', b)
    token = values('tokens', a) != values('tokens', b)
    x, y = values(grade, a), values(grade, b)
    ok = clean & ~p.flagged(k, a, opposite=flip) & ~p.flagged(k, b, opposite=flip)
    assert not np.any((x != y) & ~text) and not np.any(text & ~token)
    labels = dict(plus=x > y, minus=x < y, changed_right=text & (x == 1) & (y == 1),
                  changed_wrong=text & (x == 0) & (y == 0), changed=text, retokenized=token & ~text)
    assert np.array_equal(sum(labels[z].astype(int) for z in list(labels)[:4]), text)
    return {name: counts(mask & event, ok) for name, event in labels.items()}


def swap_tag(action, variant):
    side, weight = action
    if variant == 'intact':
        return action
    if variant == 'compact':
        return side + action
    if variant == 'fresh':
        return 'F' + weight
    assert variant in REPLACEMENTS
    return variant + action


def substitutions(p, grade, flip, label, event):
    """Follow the successful arm in each orientation using only protected grades."""
    hit, certain, _ = event
    low, high = SWITCH[label]
    names = {1: 'V0', 2: 'U1'}
    out = {}
    intact = [(k, names[s]) for k, s in zip(WIDTHS, (low, high), strict=True)]
    intact_state = code(*(p.get(grade, k, t, opposite=flip) for k, t in intact))
    both_clean = certain & ~np.logical_or.reduce([p.flagged(k, t, opposite=flip) for k, t in intact])
    for method in REPLACEMENTS:
        cells = [(k, swap_tag(names[s], method)) for k, s in zip(WIDTHS, (low, high), strict=True)]
        first, last = (p.get(grade, k, t, opposite=flip) for k, t in cells)
        clean = certain & ~np.logical_or.reduce([p.flagged(k, t, opposite=flip) for k, t in cells])
        changed_state = code(first, last)
        paired = cross_counts(intact_state, changed_state, hit, 4)
        paired_clear = cross_counts(intact_state, changed_state, clean & both_clean, 4)
        matrix = cross_counts(first, last, hit, 2)
        assert np.array_equal(paired.sum(axis=0), matrix.ravel())
        assert np.array_equal(paired.sum(axis=1), np.bincount(intact_state[hit], minlength=4))
        assert np.all(paired_clear <= paired)
        out[method] = dict(matrix=matrix.tolist(),
                           clear_matrix=cross_counts(first, last, clean, 2).tolist(),
                           both=counts(hit & (first == 1) & (last == 1), clean),
                           intact_by_replacement=paired.tolist(), clear_intact_by_replacement=paired_clear.tolist())
    return out

def cache_grid(p, grade, flip, mask, clean, k, w):
    """Keep the full sixteen patterns, and agreement with each same-length mask."""
    tags = ('UU', 'UV', 'VU', 'VV', 'hideU', 'hideV')
    uu, uv, vu, vv, a, b = (p.get(grade, k, z + w, opposite=flip) for z in tags)
    flags = [p.flagged(k, z + w, opposite=flip) for z in tags]
    clear = clean & ~np.logical_or.reduce(flags[:4])
    clear_all = clear & ~flags[4] & ~flags[5]
    cells = 8 * uu + 4 * uv + 2 * vu + vv
    matched = (a == uu) & (b == vv)
    def distribution(where):
        u = np.bincount(cells[mask & where], minlength=16)
        assert int(u.sum()) == count(mask & where)
        return u.tolist()
    out = {}
    for name, pattern in [('visual_U', 12), ('visual_V', 3), ('nonvisual_U', 10), ('nonvisual_V', 5)]:
        indicator = mask & (cells == pattern)
        out[name] = dict(compact=counts(indicator, clear), agreement=counts(indicator & matched, clear_all))
    return dict(all=distribution(np.ones_like(mask)), clear=distribution(clear),
                agreement=distribution(matched), clear_agreement=distribution(matched & clear_all), splits=out)


def at_setting(p, grade, flip, mask, clean, k, w):
    """Per-setting witnesses. Only calls in a conjunction can disqualify it."""
    events = {}
    for label, up, down in [('history', ('UU', 'hideU'), ('VV', 'hideV')),
                            ('other', ('U', 'rotateU'), ('copyU', 'hideU', 'F')),
                            ('predicted', ('V', 'rotateV'), ('copyV', 'hideV', 'F'))]:
        clear = clean & ~np.logical_or.reduce(
            [p.flagged(k, tag + w, opposite=flip) for tag in up + down])
        for d, pos, neg in [('forward', up, down), ('reverse', down, up)]:
            passes = mask.copy()
            for tag in pos + neg:
                passes &= p.get(grade, k, tag + w, opposite=flip) == int(tag in pos)
            events[label, d] = (passes, passes & clear)
    return events


def witness_union(items):
    out = {}
    for event in ('history', 'other', 'predicted', 'tail', 'any'):
        types = {'tail': ('other', 'predicted'), 'any': ('history', 'other', 'predicted')}.get(event, (event,))
        for direction in ('forward', 'reverse', 'either'):
            masks = [z for record in items for (t, d), z in record.items()
                     if t in types and direction in (d, 'either')]
            observed, clear = (np.logical_or.reduce(group) for group in zip(*masks, strict=True))
            assert not np.any(clear & ~observed)
            out[event + '.' + direction] = dict(observed=size(observed), clear=size(clear))
    return out


def scope(p, grade, flip):
    runs = {name: joint(p, grade, flip, prefix) for name, prefix in HISTORY.items()}
    links = {n: {k: anchored(v, a) for k, a in runs.items()} for n, v in runs.items()}
    probes = {}
    for key, row in runs.items():
        probes[key] = {}
        for label, event in row['special'].items():
            q = substitutions(p, grade, flip, label, event)
            if key == 'current':
                assert q['intact']['matrix'][1][1] == count(event[0])
                assert q['intact']['clear_matrix'][1][1] == count(event[1])
            probes[key][label] = q
    row = runs['current']
    common = row['g'][0] & row['g'][1]
    full = np.ones(N, bool)
    contexts = {'full': (full, full), 'common': (common, row['gclear'])}
    for label, (observed, clear, _) in row['special'].items():
        contexts[label] = (observed, clear)
    detail = {}
    witnesses = {}
    for context, (mask, clean) in contexts.items():
        grids = {}
        changes = {}
        hits = []
        for k in WIDTHS:
            for w in '01':
                grids[str(k) + '.' + w] = cache_grid(p, grade, flip, mask, clean, k, w)
                hits.append(at_setting(p, grade, flip, mask, clean, k, w))
            arms = [('U1', 'V0'), ('F1', 'F0'), ('UU1', 'VV0')]
            for w in '01':
                arms.extend([('UU' + w, 'VV' + w), ('hideU' + w, 'hideV' + w)])
                for t in 'UV':
                    arms.extend((t + w, tag) for tag in (swap_tag(t + w, v) for v in REPLACEMENTS[1:]))
            changes[str(k)] = {a + '.' + b: differences(p, grade, flip, mask, clean, k, a, b)
                               for a, b in arms}
        detail[context] = dict(size=size(mask), cache=grids, responses=changes, union=witness_union(hits))
        witnesses[context] = hits
    return dict(transitions=links, persistence=persistence(runs), probes=probes, detail=detail), witnesses


def analyze(p):
    out = dict(reader=p.model, requests=N, stages=list(HISTORY), grades={})
    for grade in GRADES:
        results = {}
        pool = {}
        for name, flip in DIRECTIONS.items():
            results[name], events = scope(p, grade, flip)
            for context, rows in events.items():
                pool.setdefault(context, []).extend(rows)
        results['union'] = {key: witness_union(items) for key, items in pool.items()}
        out['grades'][grade] = results
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reader', choices=['3', '7'])
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    print(json.dumps(analyze(Panel(args.reader, args.data)), sort_keys=True, allow_nan=False))
