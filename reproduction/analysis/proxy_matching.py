"""Build arrival laws using an anonymous short-choice matrix and no response data."""
from functools import lru_cache
from itertools import combinations
from math import lcm, prod

LAWS = ('agree', 'differ')


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _matching(code, n):
    """Return min and max costs, with counts of labeled minimizers and maximizers."""
    @lru_cache(None)
    def visit(mask):
        if not mask:
            return ((0, 1), (0, 1))
        bit = mask & -mask
        i = bit.bit_length() - 1
        rest = mask ^ bit
        assert rest
        branches = [(code[i][j], visit(rest ^ (1 << j))) for j in _bits(rest)]
        answer = []
        for a, compare in enumerate((min, max)):
            opt = compare(c + child[a][0] for c, child in branches)
            count = sum(child[a][1] for c, child in branches if c + child[a][0] == opt)
            assert count > 0
            answer.append((opt, count))
        return tuple(answer)

    def law(active):
        optima = visit(active)
        indices = tuple(_bits(active))
        total = prod(range(len(indices)-1, 0, -2))
        if optima[0][0] == optima[1][0]:
            assert optima[0][1] == optima[1][1] == total
        else:
            assert optima[0][1] + optima[1][1] <= total
        matrices = [[[0]*n for _ in range(n)] for _ in LAWS]
        for i, j in combinations(indices, 2):
            # Constrain the edge, then count every optimal completion of its complement.
            terms = visit(active ^ (1 << i) ^ (1 << j))
            for a, (target, count) in enumerate(optima):
                val, ways = terms[a]
                if val + code[i][j] == target:
                    matrices[a][i][j] = matrices[a][j][i] = ways
        for (target, count), arcs in zip(optima, matrices, strict=True):
            assert all(sum(row) == (count if i in indices else 0) for i, row in enumerate(arcs))
            assert sum(code[i][j]*arcs[i][j] for i, j in combinations(indices, 2)) == target*count
        return optima, matrices
    return law, visit.cache_clear


def schedule(matrix):
    """Exact common-denominator partner probabilities by request, singleton integrated out."""
    rows = tuple(tuple(row) for row in matrix)
    if not rows or not rows[0]:
        raise ValueError('need a nonempty short-choice array')
    n = len(rows[0])
    if not all(len(row) == n and all(type(v) is int and v >= 0 for v in row) for row in rows):
        raise ValueError('slot IDs must be nonnegative integers on a rectangular matrix')
    cost = [[sum(row[i] != row[j] for row in rows) for j in range(n)] for i in range(n)]
    solve, release = _matching(cost, n)
    out = []
    for u in (range(n) if n % 2 else (None,)):
        active = (1 << n) - 1
        if u is not None:
            active ^= 1 << u
        optima, edges = solve(active)
        if len(rows) == 1 and len(set(rows[0])) <= 2:
            k = sum(rows[0][i] != rows[0][0] for i in _bits(active))
            small = min(k, active.bit_count()-k)
            assert optima[0][0] == small % 2 and optima[1][0] == small
        out.append(dict(singleton=u, cost=[a for a, _ in optima],
                        count=[b for _, b in optima], edges=edges))
    release()
    common = lcm(*(t for row in out for t in row['count']))
    denom = common*len(out)
    numer = {name: [[0]*n for _ in range(n)] for name in LAWS}
    for a, name in enumerate(LAWS):
        for record in out:
            factor = common // record['count'][a]
            for i, j in combinations(range(n), 2):
                ways = record['edges'][a][i][j]*factor
                numer[name][i][j] += ways
                numer[name][j][i] += ways
        for i, row in enumerate(numer[name]):
            assert row[i] == 0 and n*sum(row) == denom*(n-n % 2)
    varied = any(t['cost'][0] < t['cost'][1] for t in out)
    assert varied == (numer['agree'] != numer['differ'])
    if not varied and n > 1:
        for i, j in combinations(range(n), 2):
            assert numer['agree'][i][j]*n*(n-1) == (n-n % 2)*denom
    return dict(singletons=out, denominator=denom, numerators=numer, varied=varied)


def credit_counts(plan, small, large, slots):
    """Integer coefficients for recipient calls at fixed selector decisions."""
    n = len(small[0])
    den = plan['denominator']
    assert len(small) == len(large) and den % (n if n % 2 else 1) == 0
    solo = den*(n % 2)//n
    out = {}
    for name in LAWS:
        probs = plan['numerators'][name]
        assert len(probs) == n
        out[name] = []
        for h, q in zip(large, small, strict=True):
            assert len(h) == len(q) == n and all(0 <= t < slots for t in (*h, *q))
            display = []
            for i, row in enumerate(probs):
                assert sum(row) == den-solo and row[i] == 0
                coeff = [0]*slots
                coeff[q[i]] += 2*solo
                coeff[h[i]] += den-solo
                for j, p in enumerate(row):
                    coeff[h[j]] += p
                assert min(coeff) >= 0 and sum(coeff) == 2*den
                display.append(coeff)
            out[name].append(display)
    return 2*den, out

