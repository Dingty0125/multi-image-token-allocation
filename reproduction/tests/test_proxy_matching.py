"""Exact law tests. Enumerate independently by fixing the final endpoint."""
import unittest
from collections import Counter
from itertools import product
from fractions import Fraction as F
from random import Random
from analysis import proxy_matching as p
try:
    import numpy as np
    from analysis import proxy_stress as a
except ModuleNotFoundError as e:
    if e.name != 'numpy':
        raise
    np = None


def matchings(group):
    if not group:
        yield ()
        return
    last = group[-1]
    for k, y in enumerate(group[:-1]):
        for rest in matchings(group[:k]+group[k+1:-1]):
            yield rest+((y, last),)


def full(matrix):
    n = len(matrix[0])
    solo = list(range(n)) if n % 2 else [None]
    def cost(pairs):
        return sum(row[i] != row[j] for row in matrix for i, j in pairs)
    out = []
    for u in solo:
        candidates = list(matchings([i for i in range(n) if i != u]))
        scores = list(map(cost, candidates))
        laws = [[s for s, v in zip(candidates, scores) if v == f(scores)] for f in (min, max)]
        out.append((u, laws))
    return out


def enumerate_slots(short, long, slots):
    n, d = len(short[0]), len(short)
    out = [[[[F(0)]*slots for _ in range(n)] for _ in range(d)] for _ in range(2)]
    singles = full(short)
    for u, laws in singles:
        for law, choices in enumerate(laws):
            for pairs in choices:
                size = len(singles)*len(choices)*(2**len(pairs))
                for coin in product((0, 1), repeat=len(pairs)):
                    for r, row in enumerate(out[law]):
                        if u is not None:
                            row[u][short[r][u]] += F(1, size)
                        for pick, pair in zip(coin, pairs):
                            for i in pair:
                                row[i][long[r][pair[pick]]] += F(1, size)
    return out


class LawTest(unittest.TestCase):
    def test_integer_examples(self):
        result = p.schedule([[0, 0, 0, 1, 1, 1]])
        self.assertEqual(result['singletons'][0]['count'], [9, 6])
        self.assertEqual([F(x, result['denominator']) for x in result['numerators']['agree'][0]],
                         [0, F(1,3), F(1,3), F(1,9), F(1,9), F(1,9)])
        odds = p.schedule([[0, 0, 0, 1, 1]])
        self.assertEqual([v['count'] for v in odds['singletons']], [[1, 2]]*3+[[3, 3]]*2)
        self.assertFalse(p.schedule([[0,0,0,1]])['varied'])

    def exact(self, short):
        actual = p.schedule(short)
        cases = full(short)
        self.assertEqual(len(cases), len(actual['singletons']))
        hits = [Counter(), Counter()]
        for row, (u, laws) in zip(actual['singletons'], cases):
            self.assertEqual(row['singleton'], u)
            for law, opts in enumerate(laws):
                count = Counter(pair for pairs in opts for e in pairs for pair in (e, e[::-1]))
                self.assertEqual(row['count'][law], len(opts))
                self.assertEqual(row['cost'][law], sum(h[i] != h[j] for i, j in opts[0] for h in short))
                for i, arow in enumerate(row['edges'][law]):
                    for j, mass in enumerate(arow):
                        self.assertEqual(mass, count[i, j])
                        hits[law][i, j] += F(count[i, j], len(opts)*len(cases))
        for law, key in enumerate(p.LAWS):
            for i, row in enumerate(actual['numerators'][key]):
                for j, mass in enumerate(row):
                    self.assertEqual(F(mass, actual['denominator']), hits[law][i, j])
        return actual

    def test_all_binary_quartets(self):
        tally = Counter()
        for bits in product(range(2), repeat=8):
            result = self.exact([bits[:4], bits[4:]])
            tally[tuple(result['singletons'][0]['count'])] += 1
        self.assertEqual(tally, {(3, 3): 100, (1, 2): 132, (2, 1): 24})

    def test_achievable_paired_selector_types(self):
        # Under score-vector reversal and first-slot ties, type (1, 1) cannot occur.
        tally = Counter()
        for pairs in product(((0,1), (1,0), (0,0)), repeat=4):
            x = self.exact(list(zip(*pairs, strict=True)))
            pattern = tuple(x['singletons'][0]['count'])
            tally[pattern] += 1
            if x['varied']:
                den = x['denominator']
                for i, row in enumerate(x['numerators']['agree']):
                    j = row.index(den)
                    self.assertNotEqual(i, j)
                    self.assertEqual([2*y for y in x['numerators']['differ'][i]],
                                     [0 if r in (i, j) else den for r in range(4)])
        self.assertEqual(tally, {(3,3):39, (1,2):42})

    def test_single_binary(self):
        for n in range(1, 8):
            for bits in product(range(2), repeat=n):
                self.exact([bits])

    def test_permutations_and_ternary(self):
        rng = Random(407)
        for n in range(1, 10):
            for d in (1, 2):
                matrix = [[rng.randrange(3) for _ in range(n)] for __ in range(d)]
                x = self.exact(matrix)
                for _ in range(4):
                    idx = list(range(n))
                    rng.shuffle(idx)
                    y = p.schedule([[9+row[j] if k == 0 else 19-row[j] for j in idx]
                                    for k, row in enumerate(matrix[::-1])])
                    self.assertEqual(y['denominator'], x['denominator'])
                    for name in p.LAWS:
                        self.assertEqual(y['numerators'][name],
                           [[x['numerators'][name][i][j] for j in idx] for i in idx])

    def test_uniform_longest(self):
        x = p.schedule([[1]*17])
        self.assertFalse(x['varied'])
        self.assertEqual(len(x['singletons']), 17)
        self.assertEqual(x['singletons'][9]['count'], [2027025]*2)
        for i in range(17):
            self.assertEqual(x['numerators']['agree'][0][i]*17,
                             0 if i == 0 else x['denominator'])

    def test_full_integration(self):
        rng = Random(801)
        for n in range(1, 8):
            for slots, d in ((2, 1), (3, 1), (2, 2)):
                short, long = [[[rng.randrange(slots) for _ in range(n)] for __ in range(d)]
                               for k in range(2)]
                plan = p.schedule(short)
                den, cols = p.credit_counts(plan, short, long, slots)
                for name, x in zip(p.LAWS, enumerate_slots(short, long, slots)):
                    for r, display in enumerate(cols[name]):
                        for i, row in enumerate(display):
                            self.assertEqual([F(v, den) for v in row], x[r][i])

    def test_invalid(self):
        for matrix in ([], [[]], [[True]], [[-1, 0]], [[0, 0], [0]], [[0, 1.0]], [['0']]):
            with self.assertRaises(ValueError):
                p.schedule(matrix)


@unittest.skipIf(np is None, 'numpy')
class GradeTest(unittest.TestCase):
    def arrays(self, small, large, m=2):
        return a.distributions(p.schedule([small]), [small], [large], m)

    def test_score_signs(self):
        cases = (([0,0,1,1], [0,0,1,1], (1., .5)),
                 ([0,0,1,1], [0,1,0,1], (.5, .75)),
                 ([0,0,1,1], [0,0,0,0], (1., 1.)))
        for small, large, expected in cases:
            prob, audit = self.arrays(small, large)
            grades = np.zeros((1, 4, 5, 5))
            for i, t in enumerate(large):
                grades[0, i, t] = 1
            for g, values in ((grades, expected), (1-grades, [1-x for x in expected])):
                levels, _ = a.grade(g, prob, audit)
                np.testing.assert_allclose([levels[k] for k in p.LAWS], values)
        prob, audit = self.arrays([0,0,0,1], [0,0,0,1])
        x = np.zeros((1, 4, 5, 5))
        x[0, :3, 0] = x[0, 3, 1] = 1
        x[0, 1, 1] = .5
        x[0, 2, 1] = 1
        lev, _ = a.grade(x, prob, audit)
        for k in p.LAWS:
            self.assertEqual(lev[k], 13/16)

    def test_histogram_and_sharp_bound(self):
        rng = Random(41)
        for n in range(2,10):
            for slots in (2, 3):
                for _ in range(5):
                    small, large = [[rng.randrange(slots) for _ in range(n)] for __ in range(2)]
                    prob, info = self.arrays(small, large, slots)
                    delta = prob['agree']-prob['differ']
                    np.testing.assert_allclose(delta.sum(1), 0., atol=1.e-14)
                    add = (np.arange(n)[:, None] + np.arange(slots+3)[None, :])/(n+slots+3)
                    self.assertAlmostEqual(float((delta*add).sum()), 0.)
                    self.assertAlmostEqual(float(np.maximum(delta, 0).sum()/n), info['slot_bound'])

    def test_flags_and_shared_calls(self):
        small, large = [0, 1, 0, 1], [0, 1, 0, 1]
        prob, audit = self.arrays(small, large)
        g = np.random.default_rng(42).uniform(size=(1, 4, 5))
        x = np.repeat(g[..., None], 5, axis=3)
        flags = [(0,0), (0,1), (2,0), (1,3), (3,2), (3,4)]
        for j, (i, k) in enumerate(flags):
            x[0, i, k, 3:] = [0, 1]
            if j < 3:
                x[0, i, k, 1:3] = [0, 1]
        _, observed = a.grade(x, prob, audit)
        for u, size in ((1, 3), (3, 6)):
            records = []
            for bits in product(range(2), repeat=size):
                y = g.copy()
                for ij, bit in zip(flags, bits):
                    y[(0,)+ij] = bit
                levels = {k: float((y*prob[k]).sum()/4) for k in prob}
                records.append([levels[k]-levels[b] for k, b in (t.split('-') for t in a.TERMS)])
            np.testing.assert_allclose(np.min(records, axis=0), observed[:, u], atol=1.e-13)
            np.testing.assert_allclose(np.max(records, axis=0), observed[:, u+1], atol=1.e-13)

    def test_source_decomposition(self):
        rng = np.random.default_rng(28)
        for _ in range(40):
            small, large = rng.integers(0, 2, (2, 2, 4)).tolist()
            prob, info = a.distributions(p.schedule(small), small, large, 2)
            x = np.repeat(rng.random((2,4,5,1)), 5, axis=3)
            scores, _ = a.grade(x, prob, info)
            detail = a.explanation(x, large, info, scores)
            self.assertAlmostEqual(sum(detail.values()), scores['agree']-scores['differ'])

    def test_direction_rules(self):
        def labels(j, k, l):
            return {'r.'+t: {'direction': j if t == 'agree-differ' else k if t.startswith('agree') else l}
                    for t in a.TERMS}
        self.assertTrue(a.conclusions(labels('positive','positive','negative'), 'r')['short']['predicted'])
        self.assertTrue(a.conclusions(labels('negative','negative','positive'), 'r')['balanced']['opposite'])
        self.assertFalse(a.conclusions(labels('unresolved','positive','negative'), 'r')['widen']['predicted'])


if __name__ == '__main__':
    unittest.main()

