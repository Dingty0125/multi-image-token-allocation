"""One ordered display. Decisions use selectors, budgets and question indices only."""
from functools import lru_cache
from fractions import Fraction
from itertools import combinations_with_replacement, permutations
from math import lcm
import numpy as np
from .balanced_program import exact_values, programs
from .balanced_policy import balanced_probability, check, minus, weight
from .orientation import near

READERS = ('3', '7', 's')
MENUS = ('ratio', 'one')
CELLS = tuple(m+'.'+k for m in READERS for k in MENUS)
PAGES = {'double': 2, 'triple': 3, 'window': 2}
BUDGET = 128                     # per page in the three-page width program
ANCHORS = (0, 32, 64, 128)
RIVALS = ('b576', 'short', 'widen')
POLICIES = ('spread', 'P', 'F', 'widen', 'extra', 'wide', 'C')

# Each tuple is a sum of differences (a-b) + (c-d). Combine before freeing calls.
EXCHANGE = {'T': ('C', 'Z'), 'R': ('O', 'Z'), 'Q': ('C', 'O'),
            'R-Q': ('O', 'Z', 'O', 'C'), 'A': ('U', 'Z'), 'D': ('O', 'U'),
            'D-Q': ('O', 'U', 'O', 'C'), 'C-U': ('C', 'U')}
EXTERNAL = {'A31': ('U31', 'Z'), 'D31': ('O', 'U31'),
            'D31-Q': ('O', 'U31', 'O', 'C'), 'C-U31': ('C', 'U31'),
            'U-U31': ('U', 'U31'), 'C-plurality': ('C', 'plurality'),
            'O-plurality': ('O', 'plurality'), 'O-plurality31': ('O', 'plurality31')}
PAIRING = {'H-M': ('H', 'M'),
           **{k+'-'+b: (k, b) for k in ('H', 'M') for b in RIVALS},
           **{k+'-Z': (k, 'Z') for k in ('C', 'S', 'X')}}
WINDOW_EXTRA = {k+'-'+b: (k, b) for k in ('H', 'M') for b in ('C', 'wide', 'discard')}
WINDOW_EXTRA.update({'S-X': ('S', 'X'), 'M1-M2': ('M1', 'M2')})
PARTNERS = ((1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))


def families(panel):
    assert panel in PAGES
    if panel == 'window':
        return {'pairing': tuple(PAIRING)}
    return {'exchange': tuple(EXCHANGE), **({'policies': POLICIES} if panel == 'triple' else {})}


def spread(n):
    assert type(n) is int and n >= 1
    q, r = divmod(BUDGET, n)
    path = (q+1,)*r + (q,)*(n-r)
    assert sum(384+3*j for j in path) == 384*(n+1)
    return path


def increments(n):
    return tuple(sorted(set(ANCHORS) | set(spread(n))))


def columns(panel, n):
    """In a cell the first m columns are the m orientations of its one menu."""
    oriented = tuple('slot'+str(j) for j in range(PAGES[panel]))
    balanced = ('b384', 'b576', 'b768')
    if panel == 'triple':
        balanced = tuple('b'+str(384+3*j) for j in increments(n))
    return oriented + balanced + (() if panel == 'double' else ('dense',))


def arms(panel, n, menu):
    assert menu in MENUS
    return tuple(s.replace('slot', menu) for s in columns(panel, n))


def visual(name, panel, reader):
    if name.startswith('b'):
        return int(name[1:])
    if name == 'dense':
        assert panel != 'double'
        return PAGES[panel]*(405 if reader == 's' else 768)
    return 384


def solve(grades, items, verify=False):
    """Exact binary64 objectives. The old two-page allowance and charge do not apply."""
    pay, scale = exact_values(grades, items)
    n = len(pay)
    assert items[-1] == BUDGET and scale & (scale-1) == 0
    col = tuple(map(sum, zip(*pay, strict=True)))
    blind = programs([col]*n, items, BUDGET)
    target = programs(pay, items, BUDGET)
    assert set(blind) == set(target) and {0, BUDGET} <= set(blind)
    for b, (score, path) in blind.items():
        assert score <= n*target[b][0] and path == tuple(sorted(path))
    if verify:
        # All blind count vectors, including exact and zero costs. A sorted
        # sequence is the lexicographically first permutation of its multiset.
        brute = {}
        per_item = dict(zip(items, col, strict=True))
        for path in combinations_with_replacement(items, n):
            b = sum(path)
            if b <= BUDGET:
                value = sum(map(per_item.__getitem__, path))
                if b not in brute or value > brute[b][0]:
                    brute[b] = (value, path)
        assert blind == brute

    result = {}
    for name, states in (('P', blind), ('F', target)):
        optimum = min(states, key=lambda b: (-states[b][0], b))
        result[name] = {}
        for key, b in (('cap', optimum), ('exact', BUDGET), ('zero', 0)):
            numerator, path = states[b]
            assert len(path) == n and sum(path) == b
            direct = sum((col if name == 'P' else pay[i])[items.index(j)] for i, j in enumerate(path))
            denom = scale*n*(n if name == 'P' else 1)
            assert direct == numerator and 0 <= numerator <= denom
            result[name][key] = dict(score=float(Fraction(numerator, denom)), path=list(path),
                                     spend=b, sites=384*n+3*b)
        row = result[name]
        assert row['cap']['score'] >= max(row[k]['score'] for k in ('exact', 'zero'))
    assert result['P']['zero'] == result['F']['zero']
    return result


def ceilings(balanced):
    """Reoptimize after moving flags to each endpoint, including changed optimal paths."""
    check(balanced)
    n = len(balanced)
    items = increments(n)
    assert balanced.shape == (n, len(items), 5)
    cache = {}
    tables = []
    for t in range(5):
        grades = tuple(map(tuple, balanced[:, :, t].tolist()))
        if grades not in cache:
            cache[grades] = solve(grades, items, verify=t == 0)
        tables.append(cache[grades])
    bands = {key: check(np.array([r[key]['cap']['score'] for r in tables])) for key in ('P', 'F')}
    assert np.all(bands['P'] <= bands['F'])
    return tables[0], bands


@lru_cache(maxsize=1)
def donor_orders():
    """Who arrives first within each window, for all 24 global orders per matching."""
    rows = []
    for pairing in PARTNERS:
        orders = []
        for order in permutations(range(4)):
            orders.append([next(i for i in order if i in (k, other)) for k, other in enumerate(pairing)])
        rows.append(orders)
    a = np.asarray(rows)
    assert a.shape == (3, 24, 4)
    assert np.all((a == np.arange(4)).sum(1) == 12)
    a.setflags(write=False)
    return a


def probabilities(panel, small, large, outside, collision):
    """Marginal read probabilities. All distinct requests have one physical read."""
    n = len(large)
    m = PAGES[panel]
    cols = columns(panel, n)
    assert n > 0 and len(small) == n
    assert all(type(j) is int and 0 <= j < m for row in (small, large, outside) for j in row)
    eye = np.eye(len(cols))
    constant = lambda key: np.tile(eye[cols.index(key)], (n, 1))
    C = eye[list(large)]
    base, wide = constant('b384'), constant('b768')
    out = dict(C=C, short=eye[list(small)], Z=np.tile(eye[:m].mean(0), (n, 1)),
               base=base, b576=constant('b576'), wide=wide)
    for j in range(m):
        out[cols[j]] = constant(cols[j])
    if n > 1:
        out['O'] = (C.sum(0)-C)/(n-1)
    if panel != 'double':
        out['dense'] = constant('dense')
    if panel == 'window':
        assert n == 4 and not outside and collision is None
        S, X1, X2 = (C[list(r)] for r in PARTNERS)
        X = (X1+X2)/2
        out.update(S=S, X=X, H=(C+S)/2, M=(C+X)/2, M1=(C+X1)/2, M2=(C+X2)/2,
                   discard=(C+base)/2, widen=(wide+base)/2)
        near(out['O'], (S+2*X)/3)
        near(out['M'], (out['M1']+out['M2'])/2)
        near(out['H']-out['M'], (S-X)/2)
        orders = donor_orders()
        near(C[orders].mean(1), [out[k] for k in ('H', 'M1', 'M2')])
    else:
        assert len(outside) == 32 and type(collision) is int and 0 <= collision < 32
        out['share'] = np.tile(C.mean(0), (n, 1))
        if n > 1:
            near(out['share'], (C+(n-1)*out['O'])/n)
        for token, choices in (('', outside), ('31', outside[:collision]+outside[collision+1:])):
            counts = np.bincount(choices, minlength=m)
            out['U'+token] = np.tile(eye[list(choices)].mean(0), (n, 1))
            out['plurality'+token] = constant('slot'+str(int(counts.argmax())))
        if panel == 'triple':
            out['b480'] = constant('b480')
            for key, path in (('spread', spread(n)), ('widen', (128,)+(0,)*(n-1)),
                              ('extra', (64, 64)+(0,)*(n-2) if n > 1 else (128,))):
                assert sum(path) == BUDGET and len(path) == n
                out[key] = np.zeros_like(C)
                out[key][:, m:-1] = balanced_probability(path, increments(n), True)
    matrix = np.stack(list(out.values()))
    assert matrix.min() >= 0 and matrix.max() <= 1
    near(matrix.sum(2), 1.)
    return out


def with_paths(prob, program):
    """Match P to random request order and F to the specific requests in the program."""
    out = dict(prob)
    for key in ('P', 'F'):
        for rule, suffix in (('cap', ''), ('exact', '_exact')):
            path = program[key][rule]['path']
            temp = out[key+suffix] = np.zeros_like(prob['C'])
            temp[:, 3:-1] = balanced_probability(path, increments(len(path)), key == 'P')
    return out


def coefficients(panel, prob):
    """Net mass for every contrast on each physical input and action."""
    if len(prob['C']) == 1:
        return {}
    if panel == 'window':
        terms = {**PAIRING, **WINDOW_EXTRA}
    else:
        terms = {**EXCHANGE, **EXTERNAL}
        if panel == 'triple':
            terms.update({k: ('share', k) for k in POLICIES if k not in ('P', 'F')})
    # The randomizations use denominators m, n, n-1, 31 or 32 and at most
    # two fair coins. Combine on their exact integer grid, so e.g. 2(2/3)-1-1/3
    # cancels before any flagged grade is moved to an endpoint.
    n = len(prob['C'])
    unit = lcm(PAGES[panel], n, n-1, 4, 31, 32)
    counts = {k: np.rint(unit*v).astype(np.int64) for k, v in prob.items()}
    near(np.stack(list(counts.values()))/unit, np.stack(list(prob.values())))
    result = {}
    for label, keys in terms.items():
        net = sum(counts[a]-counts[b] for a, b in zip(keys[::2], keys[1::2], strict=True))
        assert not net.sum(1).any()
        result[label] = net/unit
    if panel != 'window':
        near(result['T'], result['R']+result['Q'])
        near(result['T'], result['A']+result['D']+result['Q'])
        near(result['C-U'], result['D']+result['Q'])
    return result


def evaluate(panel, prob, net, grades, bounds=None):
    """Average input grades, then compute observed-table sensitivity on shared calls."""
    n = len(grades)
    m = PAGES[panel]
    check(grades)
    assert grades.shape == (*prob['C'].shape, 5) and 0 <= grades.min() <= grades.max() <= 1
    y = grades[:, :, 0]
    values = (np.stack(list(prob.values()))*y).sum(axis=(1, 2))/n
    levels = dict(zip(prob, values.tolist(), strict=True))
    slots = y[:, :m]
    winners = (slots == slots.max(1, keepdims=True))
    levels.update(common_best=float(slots.mean(0).max()), input_best=float(slots.max(1).mean()),
                  slot_grade_varies=float((np.ptp(slots, axis=1) > 0).mean()),
                  best_tied=float((winners.sum(1) > 1).mean()))
    for j in range(m):
        levels['wins_slot'+str(j)] = float((winners[:, j] & (winners.sum(1) == 1)).mean())
    levels['mixed_preference'] = float(not winners.all(0).any())
    assert levels['common_best'] <= levels['input_best']+1.e-12
    choices = prob['C'].argmax(1)
    if panel == 'window':
        z = slots[np.arange(n), choices[donor_orders()]].mean(2)
        near(z.mean(1), [levels[k] for k in ('H', 'M1', 'M2')])
        for key, vals in (('H', z[0]), ('M', z[1:]), ('M1', z[1]), ('M2', z[2])):
            levels[key+'_min'] = float(vals.min())
            levels[key+'_max'] = float(vals.max())
        near(levels['H']-levels['M'], (levels['S']-levels['X'])/2)
        near(levels['discard'], (levels['C']+levels['base'])/2)
    else:
        starts = slots.mean(0)[choices]
        near(starts.mean(), levels['share'])
        levels.update(earliest_min=float(starts.min()), earliest_max=float(starts.max()))
        assert levels['share'] <= levels['common_best']+1.e-12
        if panel == 'triple':
            for key in ('P', 'F'):
                near(levels[key], bounds[key][0])
                assert levels[key]+1.e-12 >= max(levels['base'], levels[key+'_exact'])
            assert max(levels[k] for k in ('widen', 'extra', 'spread')) <= levels['P_exact']+1.e-12
            assert levels['P_exact'] <= levels['F_exact']+1.e-12
    effects = {}
    if net:
        signed = np.stack(list(net.values()))
        intervals = check(weight(signed, grades).sum(axis=(1, 2))/n)
        effects.update(zip(net, intervals, strict=True))
        if panel == 'triple':
            # Oriented and balanced physical calls are disjoint. P and F are
            # monotone in the latter, so both reoptimized endpoints are sharp.
            share = check(weight(prob['share'], grades).sum(axis=(0, 1))/n)
            for key in ('P', 'F'):
                effects[key] = minus(share, bounds[key])
    return levels, effects


def prices(panel, reader, prob, selector, external, collision, text, lengths):
    """Per-display charges and expected generated positions under each policy."""
    n, m = len(selector), PAGES[panel]
    cols = columns(panel, n)
    assert len(text) == n and lengths.shape == (n, len(cols))
    assert len(external) == (0 if panel == 'window' else 32)
    assert all(type(k) is int and k > 0 for row in (selector, external, text) for k in row)
    sites = np.array([visual(k, panel, reader) for k in cols])
    paths = np.stack(list(prob.values()))
    generated = (paths*lengths).sum(axis=(1, 2))
    reads = (paths @ sites).sum(1)
    near(reads, np.rint(reads))
    costs = {}
    for key, read, length in zip(prob, reads, generated, strict=True):
        calls, unit, tokens = 0, 384, 0
        if key in ('C', 'O', 'S', 'X', 'short'):
            calls, tokens = n, sum(selector)
            if key == 'short':
                unit = 192
        elif key == 'share':
            calls, tokens = 1, sum(selector)/n
        elif key in ('H', 'M', 'M1', 'M2', 'discard'):
            calls, tokens = 2, sum(selector)/2
        elif key in ('U', 'U31', 'plurality', 'plurality31'):
            donor = external[:collision]+external[collision+1:] if key.endswith('31') else external
            calls = n if key.startswith('U') else len(donor)
            tokens = calls*sum(donor)/len(donor)
        total = calls*unit + round(float(read))
        costs[key] = dict(requests=n, calls=calls, selector_rows=m*calls, selector_visual=calls*unit,
                          reader_visual=total-calls*unit, visual=total, selector_text=tokens,
                          reader_text=sum(text), generated=float(length))
    if panel == 'window':
        assert all(costs[k]['visual'] == 2304 for k in ('H', 'M', 'M1', 'M2', 'discard', *RIVALS))
        assert costs['H']['selector_text'] == costs['M']['selector_text']
    elif panel == 'triple':
        assert all(costs[k]['visual'] == 384*(n+1)
                   for k in ('share', 'widen', 'extra', 'spread', 'P_exact', 'F_exact'))
        assert all(384*n <= costs[k]['visual'] <= 384*(n+1) for k in ('P', 'F'))
    return costs
