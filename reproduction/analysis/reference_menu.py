"""First loss of a point sign with any number of observed new answers per changed key."""
from argparse import ArgumentParser
from itertools import accumulate, product
import json
from pathlib import Path
from . import reference_inputs as data, reference_bounds as p


def problem(w, g, h, sim, sign):
    """The oriented gap starts nonnegative. Only a negative coefficient can help."""
    assert sign in (1, -1)
    active = [k for k in w if g[k] < h[k]]
    cost = tuple(sign*w[k] for k in active)
    gain = [j for j, x in enumerate(cost) if x < 0]
    cap = sum(-cost[j]*(h[active[j]]-g[active[j]]) for j in gain)
    points = {}
    for i, row in enumerate(sim):
        z = tuple(min(h[k], max(g[k], row[k]))-g[k] for k in active)
        if any(z[j] for j in gain):
            points.setdefault(z, i)
    choices = {i: z for z, i in points.items()}
    return cost, gain, cap, choices


def reduction(cost, choices, ids):
    if not ids:
        return 0
    columns = zip(*(choices[i] for i in ids), strict=True)
    return -sum(x*max(col) for x, col in zip(cost, columns, strict=True))


def optimum(cost, gain, cap, choices):
    """Merge candidate vectors by coordinatewise maximum. Keep one attaining set per state."""
    states = {(0,)*len(cost): ()}
    for k, z in choices.items():
        for old, path in list(states.items()):
            if len(path) == len(gain):
                continue
            v = tuple(map(max, old, z))
            keys = path+(k,)
            if v not in states or (len(keys), keys) < (len(states[v]), states[v]):
                states[v] = keys
    best, witness = 0, ()
    for v, keys in states.items():
        score = -sum(x*y for x, y in zip(cost, v, strict=True))
        if (-score, len(keys), keys) < (-best, len(witness), witness):
            best, witness = score, keys
    assert best == reduction(cost, choices, witness) and 0 <= best <= cap
    return best, witness


def by_witness(cost, gain, cap, choices):
    """Select at most one maximizing addition for each class whose improvement helps."""
    allowed = [[None]+[i for i, x in choices.items() if x[j]] for j in gain]
    best = 0
    for combo in product(*allowed):
        keys = {i for i in combo if i is not None}
        best = max(best, reduction(cost, choices, keys))
        if best == cap:
            break
    return best


def table(views, obj):
    data.validate(obj, views)
    rows = []
    for i, record in enumerate(obj['items']):
        pair = views[2*(i//4):2*(i//4)+2]
        labels, scores, sim = data.classes(record, pair, i%4)
        grades = [a[0] for a, b in scores]
        caps = [b[0] for a, b in scores]
        net = p.weights(pair, i%4, labels, len(scores))
        rows.append((net, grades, caps, sim))
    return rows


def threshold(total, counts):
    cumulative = list(accumulate(counts, initial=0))
    return next((i for i, x in enumerate(cumulative) if x >= total), None)


def column(name, rows, check=False):
    original = sum(w*g[k] for net, g, _, _ in rows for k, w in net[name].items())
    sign = 1 if original >= 0 else -1
    target = abs(original)
    out = []
    for i, (net, g, h, sim) in enumerate(rows):
        cost, gain, cap, options = problem(net[name], g, h, sim, sign)
        score, ids = optimum(cost, gain, cap, options)
        if check:
            assert by_witness(cost, gain, cap, options) == score
        one = max([0]+[reduction(cost, options, [k]) for k in options])
        assert 0 <= one <= score <= cap and len(ids) <= len(gain)
        _, b, c, _ = p.range_for(net[name], g, h, sim, False)
        assert (cap, one) == (b[int(sign < 0)], c[int(sign < 0)])
        out.append((i, score, ids, cap, one))
    order = sorted(out, key=lambda r: (-r[1], r[0]))
    counts = [threshold(target, sorted((r[j] for r in out), reverse=True)) for j in (3, 1, 4)]
    lower, finite, single = counts
    assert sorted(counts, key=lambda n: n if n is not None else len(rows)+1) == counts
    first = finite if finite is not None else len(rows)
    cert = [[i, list(ids)] for i, x, ids, _, _ in order[:first] if x > 0]
    assert finite is None or len(cert) == finite
    total = target-sum(r[1] for r in order[:first])
    prior = total+order[first-1][1] if first else None
    assert (total <= 0) == (finite is not None)
    assert prior is None or prior > 0
    def fraction(v):
        return sign*v/(p.DIV*len(rows))
    info = dict(est=fraction(target), lower=lower, finite=finite, single=single,
                closed=lower == finite, changed=len(cert), added=sum(len(b) for i, b in cert),
                prior=None if prior is None else fraction(prior), at=fraction(total),
                uncoupled=sum(z[1] == z[3] for z in out), certificate=cert)
    return info


def study(root=data.page.DATA, check=False):
    if not __debug__:
        raise RuntimeError('enable assertions')
    views, answers, counts = data.read(root)
    rows = table(views, answers)
    columns = {name: column(name, rows, check) for name in p.NAMES}
    return dict(metric='default.score', order=data.page.digest(answers),
                counts=counts, contrasts=columns)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=data.page.DATA)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    result = study(options.data, options.check)
    with options.out.open('x') as out:
        json.dump(result, out, allow_nan=False, indent=2)
