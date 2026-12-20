"""Counts and finite rematching averages for the binary budget comparisons.

The means describe uniformly permuting labeled outcomes under a specified
release. They are not sampling expectations. Rationals are printed as strings.
"""
from fractions import Fraction as Q
from itertools import product
import json

from . import width_links as links, layouts, strength


def blocks(panel, grade, total):
    """Return groups of (low, high) BMCO quadruples in original request order."""
    repeat = panel.startswith('sky')
    source = panel.replace('sky', 'rk') if repeat else panel
    field = links.receipt_rates if source in links.EXPANDED else links.rates
    first = field.read(field.DATA / (source + '.json.gz'))
    groups = [[] for _ in range(first['groups'])]
    if not repeat:
        rows = iter(links.yield_rows(first, grade, total))
        for i in range(len(first['examples'])):
            a, b = next(rows), next(rows)
            assert a[:2] == b[:2] and a[1] == str(i)
            assert (a[2], b[2]) == (96, 384)
            groups[int(a[0])].append((a[3:], b[3:]))
        assert next(rows, None) is None
    else:
        other = strength.read(strength.DATA / (panel + '.json.gz'))
        index = layouts.aligned(first, other)
        levels = ('f1' if total == 'fixed' else 'n1', 'n4')
        for row in other['examples']:
            names = ['B'] + [u + '14.' + str(row['slot']) for u in 'MCO']
            a, b = [tuple(row[grade][index[lev + '.' + n][1]] for n in names)
                    for lev in levels]
            groups[row['group']].append((a, b))
    assert all(len(g) == 8 for g in groups)
    return groups


def pair_state(r):
    b, m, c, o = r
    assert all(x in (0, 1) for x in r)
    return int(2*m+c) if not b and o else None


def contingency(rows):
    """Four states (neither, C only, M only, both) on the common gains."""
    matrix = [[0]*4 for _ in range(4)]
    for a, b in rows:
        i, j = pair_state(a), pair_state(b)
        if i is not None and j is not None:
            matrix[i][j] += 1
    return matrix


def margins(matrix, low, high):
    return (sum(map(sum, matrix)), sum(matrix[low]),
            sum(row[j] for row in matrix for j in high),
            sum(matrix[low][j] for j in high))


def expected(n, x, y, obs):
    """Expected overlap for one uniformly permuted side."""
    assert 0 <= x <= n and 0 <= y <= n and max(0, x+y-n) <= obs <= min(x, y)
    return Q(x*y, n) if n else Q(0)


def summarize(tables, low, high):
    values = [margins(t, low, high) for t in tables]
    n, x, y, obs = map(sum, zip(*values, strict=True))
    pool = expected(n, x, y, obs)
    pair = sum((expected(*a) for a in values), Q(0))
    fixed = variable = free_cases = minimum = maximum = 0
    between = Q(0)
    for k, u, v, w in values:
        if not k:
            continue
        lo, hi = max(0, u+v-k), min(u, v)
        assert lo <= w <= hi and hi-lo == min(u, v, k-u, k-v)
        minimum += lo
        maximum += hi
        if lo == hi:
            fixed += w
        else:
            variable += w
            free_cases += k
        between += k * (Q(u, k)-Q(x, n)) * (Q(v, k)-Q(y, n))
    assert between == pair-pool and obs == variable+fixed
    gap = None
    if 0 < x < n:
        gap = Q(obs, x) - Q(y-obs, n-x)
        assert obs-pool == gap * Q(x*(n-x), n)
    else:
        assert obs == pool == pair
    return dict(low=x, high=y, matched=obs, other=y-obs,
                pooled=pool, within=pair, rate_gap=gap, between=between,
                pooled_residual=obs-pool, within_residual=obs-pair,
                fixed_matches=fixed, variable_matches=variable,
                cases_in_variable_groups=free_cases, limits=[minimum, maximum])


def unconditional(rows):
    """Permit gain membership at the high width to move as well."""
    n, _, _, _, x, y, _, _, f = map(sum, zip(*rows, strict=True))
    pool = expected(n, x, y, f)
    pair = sum((expected(a[0], a[4], a[5], a[-1]) for a in rows), Q(0))
    return dict(pooled=pool, within=pair)


def examine(groups):
    tables = [contingency(g) for g in groups]
    mat = [[sum(t[i][j] for t in tables) for j in range(4)] for i in range(4)]
    k = sum(map(sum, mat))
    forward = summarize(tables, 1, (2,))
    backward = summarize(tables, 2, (1,))
    shared = summarize(tables, 1, (3,))
    correct = summarize(tables, 1, (2, 3))
    # The outcomes add on every request. Their separately attainable bounds
    # and variable-block counts need not add.
    for key in ('high', 'matched', 'other', 'within', 'pooled', 'within_residual',
                'pooled_residual', 'rate_gap', 'between'):
        if correct[key] is not None:
            assert correct[key] == forward[key] + shared[key]
        else:
            assert key == 'rate_gap' and forward[key] is shared[key] is None
    f, r = [[links.count(g, flag) for g in groups] for flag in (True, False)]
    signed = links.signed(f, r)
    for v, data in [(f, forward), (r, backward)]:
        old = links.summarize(v)
        assert data['limits'] == old['ranges']['common']
        assert (data['low'], data['high'], data['matched']) == tuple(
            old['totals'][term] for term in ('u', 'v', 'observed'))
    assert signed['observed'] == forward['matched']-backward['matched']
    # Within the common-gain margins, the signed change itself is fixed.
    delta = (0, -1, 1, 0)
    change = sum(mat[i][j]*(delta[j]-delta[i]) for i, j in product(range(4), repeat=2))
    assert change == forward['high']-backward['high']-backward['low']+forward['low']
    net = signed['observed']
    endpoint = signed['ranges']['common']
    share = None if not change else sorted(Q(2*t, change) for t in endpoint)
    return dict(pairs=len(groups), common=k, matrix=mat, signed_change=change,
                forward=forward, reverse=backward, also_C=shared, any_M=correct,
                net=net, net_limits=signed['ranges'],
                direct_share=Q(2*net, change) if change else None,
                direct_share_range=share,
                full_rematching=dict(forward=unconditional(f), reverse=unconditional(r)))


def report():
    names = links.PANELS + ('skytrain3', 'skytrain7')
    return {field: {name+'.'+total: examine(blocks(name, field, total))
                    for name in names for total in ('fixed', 'native')}
            for field in ('score', 'exact')}


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    print(json.dumps(report(), default=str, allow_nan=False, indent=2))
