"""One extra winner per known display. Descriptive, with the original grade table.

All policies pay for the full scan and their own two-page reader. A payload
of 576 KiB is counted once per enriched display and physical slot. This
calculation assumes a backing store and makes no latency prediction.
"""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import json
import math

from . import fetch_application as app
from .fetch_estimators import ACTIONS


def choose(scores):
    """Count distinct input wins. The API takes no labels, answers or weights."""
    if not scores or len(scores[0]) < 2:
        raise ValueError('need a physical display and at least one question')
    winners = []
    for row in scores:
        if len(row) != len(scores[0]) or not all(math.isfinite(v) for v in row):
            raise ValueError('incomplete ranking')
        # max returns the earliest physical index among equal scores.
        winners.append(max(range(len(row)), key=row.__getitem__))
    counts = Counter(winners)
    top = sorted(i for i in counts if counts[i] == max(counts.values()))
    return tuple(winners), top[0], len(top)


def one(winners, choice, multiplicity, records):
    """Integrate one display with positive raw weights. Keep exact row operands."""
    seen = Counter(winners)
    common = [p for p in seen if seen[p] == max(seen.values())]
    assert choice == min(common) and len(common) == multiplicity
    mass = F()
    values = Counter()
    residual = {slot: F() for slot in seen}
    for slot, (b, o, x, z, weight) in zip(winners, records, strict=True):
        assert 0 <= min(b, x) and max(b, x) <= z <= 1 and 0 <= o <= 1 and weight > 0
        mass += weight
        hit = slot == choice
        gain = max(o-b, 0)
        lost = max(o-z, 0)
        residual[slot] += weight*lost
        # Difference between two lengths on the same grade interval.
        def missing(a):
            return gain-max(min(o, a)-b, 0)
        assert lost == missing(z)
        policy = o if hit else x
        values.update(dict(G=weight*gain, L=weight*lost, X14=weight*x, O=weight*o,
                           plurality=weight*policy, R_X=weight*missing(policy),
                           R_P=0 if hit else weight*missing(z),
                           hit_delta=weight*(o-x) if hit else 0,
                           miss_delta=0 if hit else weight*(o-x)))
    assert sum(residual.values()) == values['L']
    values['R_star'] = values['L'] - max(residual.values())
    assert values['R_P'] == values['L'] - residual[choice]
    positive = sum(u > 0 for u in residual.values())
    assert (positive <= 1) == (values['R_star'] == 0)
    # Direct minimization over all possible winner choices, including no access.
    assert values['R_star'] == min(sum(v for s, v in residual.items() if s != p)
                                   for p in (*seen, None))
    counts = dict(displays=1, inputs=len(winners), hit_inputs=seen[choice],
                  winner_slots=len(seen), multiple_winners=int(len(seen)>1),
                  plurality_ties=int(multiplicity>1), positive_slots=positive,
                  multiple_positive=int(positive>1))
    verify(values)
    return counts, mass, values


def verify(v):
    assert 0 <= v['R_star'] <= v['R_P'] <= v['R_X'] <= v['G']
    assert v['R_P'] <= v['L'] <= v['G']
    assert v['O']-v['plurality'] == v['miss_delta']
    assert v['plurality']-v['X14'] == v['hit_delta']


def shared(obj, table, name, report):
    # Freeze all choices before reading the corresponding scores.
    plans = [choose(row['scores']) for row in obj[name]]
    total = F()
    counts, sums = Counter(), Counter()
    # Recheck both selected slots, all 21 actions and the associated record
    # counts even if this module is called separately from the main audit.
    _, expected_counts = app.panel(obj, table, name)
    assert expected_counts == report['counts']
    for e, t, plan in zip(obj[name], table[name], plans, strict=True):
        assert e['file'] == t['file']
        weight = app.doc.weight(obj, name, e, False)
        scores = []
        for slot, r, labels in zip(plan[0], t['records'], e['targets'], strict=True):
            assert r['ordered'][r['winner']] == slot
            assert all(len(g) == len(labels) > 0 for g in r['answers'])
            a = app.old.credits(r['answers'])[:, 0]
            b, o, x, z = (F(float(v)) for v in (a[4], a[19], a[15], max(a[:18])))
            scores.append((b, o, x, z, weight))
        c, m, v = one(*plan, scores)
        total += m
        counts.update(c)
        sums.update(v)
    verify(sums)
    assert counts['displays'] == (398 if name == 'long' else 121)
    assert counts['inputs'] == report['counts']['inputs']
    assert total == (F(358794655, 1105104) if name == 'long' else 121)
    assert (counts['multiple_positive'] == 0) == (sums['R_star'] == 0)
    means = {k: float(v/total) for k, v in sums.items()}
    for key in ('G', 'L', 'O', 'X14'):
        assert abs(means[key] - report['scores']['ANLS'][key]) < 1e-13
    assert 576*1024 == report['cost']['extra_per_request']['O']
    kib = dict(X14=0, plurality=576*counts['displays'], O=576*counts['winner_slots'])
    return dict(counts=dict(counts), mass=str(total), means=means, extra_KiB=kib)


def audit(obj, table, report):
    app.doc.validate(obj)
    assert tuple(table['actions']) == ACTIONS and table['physical'] == app.checksum(obj)
    assert (ACTIONS[4], ACTIONS[15], ACTIONS[18], ACTIONS[19]) == ('U8', 'X14', 'V8', 'V14')
    return {k: shared(obj, table, k, report['panels'][k]) for k in app.PANELS}


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    p = ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    p.add_argument('--data', type=Path, default=app.doc.data.DATA)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    result = audit(*app.read(a.data), json.loads(a.report.read_bytes()))
    output = json.dumps(result, indent=2, allow_nan=False)
    if a.output:
        with a.output.open('x') as f:
            f.write(output+'\n')
    else:
        print(output)
