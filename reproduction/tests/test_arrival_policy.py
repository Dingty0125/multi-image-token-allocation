"""Independent order, width-assignment and flagged-answer enumerations."""
from fractions import Fraction
from itertools import permutations, product
from math import nextafter
import unittest

try:
    import numpy as np
    from analysis import arrival_policy as p
except ModuleNotFoundError as e:
    if e.name != 'numpy':
        raise
    np = None


PARTITIONS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def window_orders(small, large):
    """Four equally probable choices of the two first arrivals in each matching."""
    actions = {k: np.zeros((4, 6)) for k in ('C', 'S', 'X', 'H', 'M', 'M1', 'M2', 'short', 'discard', 'widen')}
    for m, pairs in enumerate(PARTITIONS):
        for first in product(*pairs):
            for (a, b), donor in zip(pairs, first, strict=True):
                for i, partner in ((a, b), (b, a)):
                    if m == 0:
                        actions['C'][i, large[i]] += .25
                        actions['short'][i, small[i]] += .25
                        actions['H'][i, large[donor]] += .25
                        actions['S'][i, large[partner]] += .25
                    else:
                        actions['X'][i, large[partner]] += .125
                        actions['M'][i, large[donor]] += .125
                        actions['M'+str(m)][i, large[donor]] += .25
                    actions['discard'][i, large[i] if i == donor else 2] += 1/12
                    actions['widen'][i, 4 if i == donor else 2] += 1/12
    return actions


def brute(table, items):
    """Explicitly average all permutations for every feasible schedule, with exact fractions."""
    n = len(table)
    scores = [[Fraction(float(z)) for z in row] for row in table]
    schedules = []
    orders = list(permutations(range(n)))
    for indices in product(range(len(items)), repeat=n):
        path = tuple(items[j] for j in indices)
        if sum(path) <= 128:
            values = [sum(scores[i][j] for i, j in zip(perm, indices, strict=True))/n for perm in orders]
            schedules.append((sum(path), path, sum(values)/len(values), values[0]))
    table = {}
    for j, key in enumerate(('P', 'F'), 2):
        table[key] = {}
        for rule, budget in (('cap', None), ('exact', 128), ('zero', 0)):
            rows = [row for row in schedules if budget is None or row[0] == budget]
            best = min(rows, key=lambda r: (-r[j], r[0], r[1]))
            table[key][rule] = dict(spend=best[0], sites=384*n+3*best[0], path=list(best[1]), score=float(best[j]))
    return table


def actual(panel, small, large, outside, collision, grades):
    prob = p.probabilities(panel, small, large, outside, collision)
    net = p.coefficients(panel, prob)
    bounds = None
    if panel == 'triple':
        program, bounds = p.ceilings(grades[:, 3:-1])
        prob = p.with_paths(prob, program)
    return p.evaluate(panel, prob, net, grades, bounds)


def deterministic(panel, small, large, outside, y):
    """Independent point score, with no use of the production incidence or ceiling code."""
    n = len(large)
    m = 3 if panel == 'triple' else 2
    Z = y[:, :m].mean()
    C = np.mean([y[i, large[i]] for i in range(n)])
    if panel == 'window':
        a = window_orders(small, large)
        r = {name: (path*y).sum()/4 for name, path in a.items()}
        r.update(Z=Z, b576=y[:, 3].mean(), wide=y[:, 4].mean())
        pairs = ['H-M', 'C-Z', 'S-Z', 'X-Z', 'S-X', 'M1-M2']
        pairs += [k+'-'+b for k in ('H', 'M') for b in ('b576', 'short', 'widen', 'C', 'wide', 'discard')]
        return {key: r[key.split('-')[0]]-r[key.split('-')[1]] for key in pairs}
    O = np.mean([y[i, large[j]] for i, j in permutations(range(n), 2)])
    out = {'T': C-Z, 'R': O-Z, 'Q': C-O, 'R-Q': (O-Z)-(C-O)}
    for suffix, choices in (('', outside), ('31', outside[:27]+outside[28:])):
        U = float(np.mean([y[i, v] for i in range(n) for v in choices]))
        top = max(range(m), key=choices.count)
        out.update({'A'+suffix: U-Z, 'D'+suffix: O-U, 'D'+suffix+'-Q': (O-U)-(C-O),
                    'C-U'+suffix: C-U, 'O-plurality'+suffix: O-y[:, top].mean()})
        if not suffix:
            out['C-plurality'] = C-y[:, top].mean()
    out['U-U31'] = out['A']-out['A31']
    if panel == 'triple':
        share = np.mean([y[i, slot] for i in range(n) for slot in large])
        assert n == 3
        items = (0, 32, 42, 43, 64, 128)
        optim = brute(y[:, 3:-1], items)
        scores = {k: optim[k]['cap']['score'] for k in ('P', 'F')}
        scores.update(C=C, wide=y[:, 8].mean())
        for k, path in [('spread', (43, 43, 42)), ('widen', (128, 0, 0)), ('extra', (64, 64, 0))]:
            scores[k] = np.mean([y[i, 3+items.index(t)] for order in permutations(range(n))
                                 for i, t in zip(order, path, strict=True)])
        out.update({k: share-v for k, v in scores.items()})
    return out


@unittest.skipUnless(np is not None, 'requires numpy')
class ArrivalPolicy(unittest.TestCase):
    def test_every_window_choice(self):
        for bits in product((0, 1), repeat=8):
            small, large = list(bits[:4]), list(bits[4:])
            actuals = p.probabilities('window', small, large, [], None)
            explicit = window_orders(small, large)
            np.testing.assert_allclose([actuals[k] for k in explicit], list(explicit.values()), atol=1.e-12, rtol=0)
            expected = np.mean([np.eye(6)[[large[j] for j in perm]] for perm in permutations(range(4))
                                if all(i != j for i, j in enumerate(perm))], axis=0)
            np.testing.assert_allclose(actuals['O'], expected, atol=1.e-12, rtol=0)

    def test_order_flip_and_equal_text(self):
        rng = np.random.default_rng(62)
        lengths = rng.integers(1, 33, size=(4, 6))
        text = [19, 20, 29, 17]
        selector = [26, 40, 84, 100]
        small, large = [1, 1, 0, 0], [0, 1, 1, 0]
        g = np.repeat(rng.random((4, 6, 1)), 5, axis=2)
        direct, scores = actual('window', small, large, [], None, g)
        reflected, reverse = actual('window', [1-i for i in small], [1-i for i in large], [], None,
                                    g[:, [1, 0, 2, 3, 4, 5]])
        for k in scores:
            np.testing.assert_allclose(scores[k], reverse[k], atol=1.e-12, rtol=0)
        self.assertAlmostEqual(direct['slot1'], reflected['slot0'])
        plan = p.probabilities('window', small, large, [], None)
        costs = p.prices('window', 's', plan, selector, [], None, text, lengths)
        self.assertEqual(costs['dense']['visual'], 4*810)
        for k, action in window_orders(small, large).items():
            self.assertAlmostEqual(costs[k]['generated'], (action*lengths).sum())
            self.assertEqual(costs[k]['reader_text'], sum(text))
        for key in ['H', 'M', 'M1', 'M2', 'discard', 'short', 'widen', 'b576']:
            self.assertEqual(costs[key]['visual'], 2304)
        for key in ['H', 'M', 'M1', 'M2', 'discard']:
            self.assertEqual(costs[key]['selector_text'], sum(selector)/2)
            self.assertEqual(costs[key]['selector_rows'], 4)
        self.assertEqual(costs['short']['selector_text'], sum(selector))
        self.assertEqual(costs['short']['selector_rows'], 8)

    def test_natural_orders_and_external_ties(self):
        for panel, outside in [('double', [0, 1]*16), ('triple', [1, 2]*16)]:
            for n in range(1, 6):
                m = 2 if panel == 'double' else 3
                for bits in product(range(m), repeat=n):
                    z = p.probabilities(panel, [0]*n, list(bits), outside, 0)
                    self.assertTrue((z['plurality'][:, m-2] == 1).all())
                    self.assertTrue((z['plurality31'][:, m-1] == 1).all())
                    self.assertAlmostEqual(z['U31'][0, m-1], 16/31)
                    for slot in range(m):
                        self.assertAlmostEqual(z['share'][0, slot], bits.count(slot)/n)
                        if n > 1:
                            for i in range(n):
                                others = [bits[j] for j in range(n) if j != i]
                                self.assertAlmostEqual(z['O'][i, slot], others.count(slot)/(n-1))
                    self.assertEqual('O' in z, n > 1)

    def test_program_against_assignments(self):
        rng = np.random.default_rng(8917)
        for n in range(1, 5):
            inc = p.increments(n)
            for x in (rng.random((n, len(inc))), np.full((n, len(inc)), .75),
                      rng.integers(2, size=(n, len(inc)))):
                self.assertEqual(p.solve(x, inc, True), brute(x, inc))
        a = [[1., 1., 1., 1.], [.5, .5, .5, nextafter(.5, 1.)]]
        t = p.solve(a, (0, 32, 64, 128))
        for k in ('P', 'F'):
            self.assertEqual(t[k]['cap']['path'], [0, 128])
        uneven = p.solve([[0, 0, 0, 1], [1, 1, 1, 1]], (0, 32, 64, 128))
        self.assertEqual(uneven['P']['cap']['score'], .75)
        self.assertEqual(uneven['F']['cap']['path'], [128, 0])
        self.assertEqual(uneven['F']['cap']['score'], 1.)

    def test_three_page_prices_and_assignments(self):
        rng = np.random.default_rng(7906)
        for n in range(1, 12):
            q, r = divmod(128, n)
            spread = [q+1]*r+[q]*(n-r)
            items = sorted(set([0, 32, 64, 128]+spread))
            self.assertEqual(list(p.increments(n)), items)
            self.assertEqual(list(p.spread(n)), spread)
            large = rng.integers(3, size=n).tolist()
            z = p.probabilities('triple', [0]*n, large, [1, 2]*16, 27)
            y = rng.random((n, len(items)))
            program, _ = p.ceilings(np.repeat(y[:, :, None], 5, axis=2))
            z = p.with_paths(z, program)
            lengths = rng.integers(1, 33, size=z['C'].shape)
            for reader in ('3', '7', 's'):
                costs = p.prices('triple', reader, z, [24]*n, list(range(1, 33)), 27, [19]*n, lengths)
                self.assertEqual(costs['dense']['visual'], (1215 if reader == 's' else 2304)*n)
                self.assertEqual(costs['share']['selector_text'], 24)
                self.assertEqual(costs['U']['selector_text'], 16.5*n)
                self.assertAlmostEqual(costs['U31']['selector_text'], (528-28)*n/31)
                self.assertEqual(costs['plurality']['selector_rows'], 96)
                self.assertEqual(costs['plurality31']['selector_text'], 500)
                for key in ('spread', 'widen', 'extra', 'share', 'P_exact', 'F_exact'):
                    self.assertEqual(costs[key]['visual'], 384*(n+1))
                for k in ('P', 'F'):
                    self.assertEqual(costs[k]['visual'], 384*n+3*sum(program[k]['cap']['path']))
            if n <= 5:
                plans = dict(spread=spread, widen=[128]+[0]*(n-1),
                             extra=[64, 64]+[0]*(n-2) if n > 1 else [128],
                             P=program['P']['cap']['path'], F=program['F']['cap']['path'])
                for k, path in plans.items():
                    order = [range(n)] if k == 'F' else permutations(range(n))
                    values = [sum(lengths[i, 3+items.index(v)] for i, v in zip(row, path, strict=True)) for row in order]
                    self.assertAlmostEqual(costs[k]['generated'], sum(values)/len(values))

    def test_flagged_call_corners(self):
        rng = np.random.default_rng(611)
        for panel, small, large, free, later in (
            ('window', [0, 1, 1, 1], [0, 0, 1, 0], [(0, 0), (1, 1), (2, 3)], (3, 4)),
            ('double', [0, 0, 0], [1, 0, 1], [(0, 0), (1, 0), (1, 1)], (2, 1)),
            ('triple', [2, 2, 0], [1, 0, 1], [(0, 0), (1, 0), (1, 3), (2, 6)], (1, 8))):
            outside = [] if panel == 'window' else [i % p.PAGES[panel] for i in range(32)]
            n = len(large)
            size = (n, len(p.columns(panel, n)))
            y = rng.integers(0, 5, size=size)/4
            x = np.repeat(y[:, :, None], 5, axis=2)
            for at in free:
                x[at][1:] = (0, 1, 0, 1)
            x[later][3:] = (0, 1)
            _, measured = actual(panel, small, large, outside, 27 if outside else None, x)
            central = deterministic(panel, small, large, outside, y)
            self.assertEqual(set(central), set(measured))
            for step, flags in [(1, free), (3, free+[later])]:
                options = []
                for choice in product((0, 1), repeat=len(flags)):
                    z = y.copy()
                    for at, v in zip(flags, choice, strict=True):
                        z[at] = v
                    options.append(deterministic(panel, small, large, outside, z))
                for k, row in measured.items():
                    self.assertAlmostEqual(row[0], central[k], msg=k)
                    self.assertAlmostEqual(row[step], min(v[k] for v in options), msg=k)
                    self.assertAlmostEqual(row[step+1], max(v[k] for v in options), msg=k)

    def test_exact_cancellation(self):
        # Input zero has own mass 1, O mass 2/3 and Z mass 1/3 on the first slot.
        prob = p.probabilities('triple', [0]*4, [0, 0, 0, 1], [0]*32, 27)
        self.assertEqual(p.coefficients('triple', prob)['R-Q'][0, 0], 0)
        # For input zero, O mixes its C and U equally. Both coefficients in 2O-U-C vanish.
        y = np.full((3, 5, 5), .5)
        y[0, :2, 1:] = [0, 1, 0, 1]
        _, effect = actual('double', [0]*3, [0, 0, 1], [1]*32, 27, y)
        self.assertTrue(np.all(effect['D-Q'] == 0))
        self.assertLess(effect['D'][1], 0)
        y = np.full((4, 6, 5), .5)
        y[:, :, 1:] = [0, 1, 0, 1]
        _, effect = actual('window', [1]*4, [1]*4, [], None, y)
        for k in ('H-M', 'H-short', 'M-short', 'S-X', 'H-C', 'M-C'):
            self.assertTrue(np.all(effect[k] == 0), k)


if __name__ == '__main__':
    unittest.main()
