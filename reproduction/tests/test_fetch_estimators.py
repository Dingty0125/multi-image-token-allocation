"""Synthetic checks for the matched fetch estimators. No reader records required."""
from itertools import product
import json
import unittest

try:
    import numpy as np
    from analysis import fetch_estimators as f
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    np = None


def direct(row):
    """Independent action indices and a piecewise expression for the last contrast."""
    b, m, x, o, t = (row[j] for j in (4, 6, 15, 19, 20))
    z = max(row[:18])
    last = 0. if o <= b else (b - o if o <= z else (o - z) - (z - b))
    return o - b, o - m, o - x, o - t, o - z, last


@unittest.skipIf(np is None, 'requires NumPy')
class FetchLevels(unittest.TestCase):
    def test_layout_partial_credit_and_common_thresholds(self):
        steps = (0, 1, 2, 4, 8, 12, 14, 15, 16)
        expected = tuple(k + str(s) for k in 'UX' for s in steps) + ('V8', 'V14', 'Hard16')
        self.assertEqual(f.ACTIONS, expected)
        self.assertEqual(f.TERMS, ('O-B', 'O-M', 'O-X14', 'O-Hard16', 'O-Z', '2L-G'))
        a = np.zeros((1, 21))
        a[0, [4, 6, 18, 19, 15, 20, 13, 1, 16]] = [.15, .45, .68, .85, .7, .2, .4, .6, .75]
        d = f.per_request(a)
        np.testing.assert_allclose(d['primary'], [[.7, .4, .15, .65, .1, -.5]])
        names = ('W5', 'W', 'Z', 'G', 'L5', 'LW', 'L', 'U_gain', 'X_gain', 'X8-C', 'M-C')
        np.testing.assert_allclose([d[k][0] for k in names],
                                   [.45, .6, .75, .7, .4, .25, .1, .45, .15, -.28, -.23])
        np.testing.assert_allclose(d['recovery'][0], [[.15, 0., 0., 0.], [.17, .23, 0., .3],
                                                     [0., 0., 0., 0.], [0., 0., 0., .15]])

    def test_all_binary_patterns_and_ties(self):
        a = np.zeros((16, 21))
        a[:, [4, 19, 6, 18]] = list(product((0, 1), repeat=4))
        np.testing.assert_array_equal(f.per_request(a)['recovery'].reshape(16, 16), np.eye(16))
        x = np.zeros((2, 21))
        x[0, 0] = x[1, 9] = 1.
        x[:, 19] = .75
        stats = f.summary(x, [2, 2])
        self.assertEqual(stats['best_fixed'], dict(actions=['U0', 'X0'], value=.5, **{'O-best': .25}))
        self.assertEqual(stats['Z'], 1.)
        self.assertEqual(stats['reverse'], .25)
        self.assertEqual(stats['primary']['O-Z'], -.25)
        self.assertEqual(stats['changes']['higher_count'][0][9], 1)
        self.assertEqual(stats['changes']['higher'][9][0], .5)
        self.assertEqual(stats['changes']['positive'][19][9], .375)
        self.assertEqual(stats['changes']['positive'][9][19], .125)
        self.assertEqual(stats['changes']['actions'][-3:], ['W5', 'W', 'Z'])
        self.assertEqual(tuple(stats['levels']), f.ACTIONS)
        json.dumps(stats, allow_nan=False)

    def test_ratio_of_means_and_zero_gain(self):
        a = np.zeros((2, 21))
        a[:, 19] = [1., .5]
        a[0, [6, 13]] = [.4, .7]
        stats = f.summary(a, [3, 1], changes=False)
        self.assertNotIn('changes', stats)
        self.assertAlmostEqual(stats['G'], .875)
        self.assertAlmostEqual(stats['L'], .35)
        self.assertAlmostEqual(stats['ratios']['L/G'], .4)
        self.assertAlmostEqual(stats['recovery']['gain']['only_M'], .3)
        self.assertEqual(stats, f.summary(a, [12, 4], changes=False))
        a[:, 4] = 1.
        stats = f.summary(a, [3, 1], changes=False)
        self.assertEqual(stats['loss'], .125)
        self.assertTrue(all(v is None for v in stats['ratios'].values()))

    def test_weight_normalization_at_large_scale(self):
        a = np.zeros((2, 21))
        a[:, 19] = 1.
        a[1, 4] = 1.
        stats = f.summary(a, [1.6e308, .8e308])
        self.assertEqual(stats['O'], 1.)
        self.assertAlmostEqual(stats['G'], 2 / 3)
        self.assertEqual(stats['G'], stats['changes']['positive'][19][4])

    def test_pointwise_identities(self):
        a = np.random.default_rng(432).random((237, 21))
        d = f.per_request(a)
        np.testing.assert_allclose(d['primary'], [direct(row) for row in a], atol=1e-15)
        np.testing.assert_allclose(d['G'], d['U_gain'] + d['X_gain'] + d['L'])
        np.testing.assert_allclose(d['G'] - d['loss'], d['primary'][:, 0])
        np.testing.assert_allclose(d['L'] - d['reverse'], d['primary'][:, 4])
        self.assertTrue((d['L5'] >= d['LW']).all() and (d['LW'] >= d['L']).all())
        np.testing.assert_allclose(d['recovery'].sum(axis=(1, 2)), 1.)
        np.testing.assert_allclose(d['recovery'][:, 1].sum(axis=1), d['G'])
        np.testing.assert_allclose(d['recovery'][:, 2].sum(axis=1), d['loss'])
        np.testing.assert_allclose((d['recovery'][:, :, 2] - d['recovery'][:, :, 1]).sum(1), d['M-C'])


@unittest.skipIf(np is None, 'requires NumPy')
class FetchBounds(unittest.TestCase):
    def test_reuse_of_B_and_copy(self):
        a = np.zeros((2, 21))
        a[:, 19] = .75
        a[1, 4] = .25
        free = np.zeros_like(a, bool)
        free[0, 4] = free[1, 15] = True
        x = f.bounds(a, free)
        # For row 0 Z equals B for every assignment, so 2L-G equals G.
        np.testing.assert_array_equal(x[0, :, 5], [0., .75])
        np.testing.assert_array_equal(x[0, :, 0], x[0, :, 4])
        # In row 1 X14 can raise Z, but Z cannot fall below the fixed B.
        np.testing.assert_array_equal(x[1, :, 2], [-.25, .75])
        np.testing.assert_array_equal(x[1, :, 4], [-.25, .5])
        np.testing.assert_array_equal(x[1, :, 5], [-.5, .5])
        pooled = f.stability(a, free, [1., 3.])
        self.assertEqual(pooled['2L-G'], [-.375, .5625])
        self.assertEqual(tuple(pooled), f.TERMS)

    def test_interior_extrema(self):
        a = np.zeros((2, 21))
        a[:, [4, 19, 0]] = [.2, .75, .6]
        free = np.zeros_like(a, bool)
        free[0, 19] = free[1, 4] = True
        x = f.bounds(a, free)
        # Row 0 reaches the minimum at O=.6 and row 1 the maximum at B=.6.
        np.testing.assert_allclose(x[:, :, -1], [[-.4, 0.], [-.45, .15]], atol=1e-15)
        for i, col in enumerate((19, 4)):
            a[i, col] = .6
            self.assertAlmostEqual(direct(a[i])[-1], x[i, i, -1])

    def test_all_masks_against_independent_grid(self):
        # All fixed endpoints are on the quarter grid. Search every completion
        # on that grid for each subset of six calls, including tied maxima.
        cols = [4, 6, 9, 15, 19, 20]
        a = np.zeros((64, 21))
        a[:, [0, *cols]] = [.25, .5, .25, .75, .5, .75, .25]
        flags = np.zeros_like(a, bool)
        flags[:, cols] = list(product((False, True), repeat=6))
        limits = f.bounds(a, flags)
        for i, (base, free) in enumerate(zip(a, flags, strict=True)):
            row = base.copy()
            trials = []
            for vals in product((0., .25, .5, .75, 1.), repeat=int(free.sum())):
                row[free] = vals
                trials.append(direct(row))
            np.testing.assert_array_equal(limits[i], [np.min(trials, axis=0), np.max(trials, axis=0)])

    def test_nested_flags_and_all_free(self):
        rng = np.random.default_rng(231)
        a = rng.random((119, 21))
        first = rng.random(a.shape) < .12
        any_step = first | (rng.random(a.shape) < .22)
        p, q = f.bounds(a, first), f.bounds(a, any_step)
        point = f.per_request(a)['primary']
        self.assertTrue((q[:, 0] <= p[:, 0]).all() and (p[:, 1] <= q[:, 1]).all())
        self.assertTrue((p[:, 0] <= point).all() and (point <= p[:, 1]).all())
        np.testing.assert_array_equal(f.bounds(a, np.zeros_like(a, bool))[:, 0], point)
        all_free = f.bounds(a, np.ones_like(a, bool))
        np.testing.assert_array_equal(all_free[:, 0], -1.)
        np.testing.assert_array_equal(all_free[:, 1], 1.)

    def test_three_axis_vertices_with_continuous_grades(self):
        rng = np.random.default_rng(887)
        a = rng.random((175, 21))
        free = rng.random(a.shape) < .05
        free[:, [4, 19]] = rng.random((len(a), 2)) < .5
        limits = f.bounds(a, free)
        others = [j for j in range(18) if j != 4]
        for i, (row, mask) in enumerate(zip(a, free, strict=True)):
            lo = np.where(mask, 0., row)
            hi = np.where(mask, 1., row)
            axes = [(lo[19], hi[19]), (lo[4], hi[4]), (max(lo[others]), max(hi[others]))]
            ends = {x for pair in axes for x in pair}
            choices = [[x for x in ends if low <= x <= high] for low, high in axes]
            values = [2 * max(0., o - max(b, r)) - max(0., o - b) for o, b, r in product(*choices)]
            np.testing.assert_array_equal(limits[i, :, 5], [min(values), max(values)])


def reference(panels):
    """Directly reweight each input by the number of times its cluster was drawn."""
    rng = np.random.Generator(np.random.PCG64(261365))
    centers, samples = [], []
    for a, w, ids, groups in panels:
        values = np.array([direct(row) for row in a])
        centers.append(np.average(values, axis=0, weights=w))
        draw = rng.integers(groups, size=(100000, groups))
        mass = np.column_stack([(draw == j).sum(axis=1) for j in ids]) * w
        samples.append((mass @ values) / mass.sum(axis=1, keepdims=True))
    center = np.concatenate(centers)
    reps = np.column_stack(samples)
    se = reps.std(axis=0, ddof=1)
    q = np.max(np.abs(reps - center) / se, axis=1)
    critical = sorted(q)[94999]
    return critical, np.column_stack((center, se, center - critical * se, center + critical * se))


@unittest.skipIf(np is None, 'requires NumPy')
class FetchFamily(unittest.TestCase):
    def test_stream_order_and_broader_restart(self):
        rng = np.random.default_rng(386)
        a, b = rng.random((12, 21)), rng.random((9, 21))
        w, v = rng.integers(1, 7, 12), rng.integers(1, 8, 9)
        # MP cluster 4 is inactive. Different group counts force different
        # stream segments for the external replicates after the restart.
        for m, n, ids, other in [(10, 7, [0, 0, 1, 2, 3, 5, 5, 6, 7, 8, 9, 9], [0, 0, 1, 2, 3, 4, 5, 5, 6]),
                                 (5, 4, [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4], [0, 0, 0, 1, 1, 2, 2, 2, 3])]:
            panels = ((a, w, ids, m), (b, v, other, n))
            result = f.family(*panels)
            self.assertEqual(result['seed'], 261365)
            self.assertEqual(result['replicates'], 100000)
            self.assertEqual(result['order'], 95000)
            self.assertEqual(result['groups'], [m, n])
            self.assertEqual(result['active'], [len(set(ids)), len(set(other))])
            critical, expected = reference(panels)
            self.assertAlmostEqual(result['critical'], critical, places=11)
            names = [f'{key}.{term}' for key in ('long', 'external') for term in f.TERMS]
            self.assertEqual(list(result['interval']), names)
            observed = [[result['interval'][k][t] for t in ('value', 'se', 'low', 'high')] for k in names]
            np.testing.assert_allclose(observed, expected, atol=2e-12, rtol=0.)
            json.dumps(result, allow_nan=False)

    def test_quantile_rank_and_centering(self):
        deviation = np.arange(100000, dtype=float)
        se, critical = f._simultaneous(deviation[:, None])
        self.assertAlmostEqual(se[0], np.sqrt(100000 * 100001 / 12), places=9)
        self.assertAlmostEqual(critical * se[0], 94999., places=8)
        self.assertNotAlmostEqual(critical * se[0], np.quantile(deviation, .95))

    def test_constants_including_equal_cluster_means(self):
        x = np.zeros((5, 21))
        x[:, 19] = [0., 1., .5, .5, .5]
        panel = (x, [1., 1., 2., 3., 5.], [0, 0, 1, 2, 2], 3)
        result = f.family(panel, panel)
        self.assertIsNone(result['critical'])
        self.assertEqual(result['supported'], {'long': False, 'external': False})
        for row in result['interval'].values():
            self.assertEqual(row, dict(value=.5, se=0., low=None, high=None, sign=0))

    def test_equal_ratios_with_unequal_cluster_masses(self):
        x = np.zeros((24, 21))
        x[::4, 19] = 1.
        weights = np.repeat([2., .5, .01, .10, .33, .9], 4)
        ids = np.arange(len(x)) // 4
        panel = (x, weights, ids, 6)
        result = f.family(panel, panel)
        self.assertIsNone(result['critical'])
        for row in result['interval'].values():
            self.assertEqual(row, dict(value=.25, se=0., low=None, high=None, sign=0))
        # A genuine difference, even of one representable step, must survive.
        y = x.copy()
        y[0, 19] = np.nextafter(1., 0.)
        varied = f.family(panel, (y, weights, ids, 6))
        self.assertGreater(varied['interval']['external.O-B']['se'], 0.)

    def test_fraction_weights_with_mixed_denominators(self):
        from fractions import Fraction
        # Four quarters at one, three thirds at zero, one fifth at half.
        y = np.zeros((8, 21))
        y[:4, 19] = 1.
        y[7, 19] = .5
        weights = [Fraction(1, 4)] * 4 + [Fraction(1, 3)] * 3 + [Fraction(1, 5)]
        panel = (y, weights, [0]*7 + [1], 2)
        result = f.family(panel, panel)
        self.assertIsNone(result['critical'])
        self.assertEqual(result['supported'], {'long': False, 'external': False})
        for row in result['interval'].values():
            self.assertEqual(row, dict(value=.5, se=0., low=None, high=None, sign=0))
        y[7, 19] = np.nextafter(.5, 1.)
        changed = f.family(panel, panel)
        self.assertGreater(changed['interval']['long.O-B']['se'], 0.)

    def test_fixed_conjunction_and_reversals(self):
        a = np.zeros((9, 21))
        a[:, 19] = np.linspace(.8, .9, 9)
        a[:, 20] = 1.
        b = a.copy()
        b[:, 15] = b[:, 19] - .25
        args = (np.arange(1, 10), np.arange(9), 9)
        result = f.family((a, *args), (b, *args))
        self.assertEqual(result['supported'], {'long': True, 'external': False})
        for key in ('long', 'external'):
            self.assertEqual(result['interval'][key + '.O-Hard16']['sign'], -1)
            self.assertEqual(result['interval'][key + '.O-M']['sign'], 1)
        self.assertEqual(result['interval']['external.O-X14'],
                         dict(value=.25, se=0., low=None, high=None, sign=0))

    def test_guard_in_raw_credit_and_independent_replay(self):
        self.assertEqual(f._sign(1e-12, .1), 0)
        self.assertEqual(f._sign(-.1, -1e-12), 0)
        for offset, sign in [(0., 0), (5e-13, 0), (1.5e-12, 1)]:
            a = np.zeros((2, 21))
            a[:, 0] = 1.
            a[:, 19] = .5
            a[:, 4] = [.5 - offset, .25 - offset]
            args = ([1, 1], (0, 1), 2)
            result = f.family((a, *args), (np.ones_like(a), *args))
            self.assertEqual(result['checked_near_zero'], ['long.O-B', 'long.2L-G'])
            self.assertEqual(result['interval']['long.O-B']['sign'], sign)
            self.assertEqual(result['interval']['long.2L-G']['sign'], -sign)

    def test_boundary_replay_in_presence_of_subtraction_cancellation(self):
        # A small deviation in a different column than the one hitting zero.
        y = np.zeros((2, 21))
        y[:, 19] = [.7, 1.]
        y[:, 6] = [.7, .7]
        y[:, 15] = [0., .3]
        args = ([1, 1], [0, 1], 2)
        result = f.family((y, *args), (np.zeros_like(y), *args))
        self.assertIn('long.O-M', result['checked_near_zero'])
        z = result['interval']
        self.assertEqual(z['long.O-M']['sign'], 0)
        self.assertEqual(z['long.O-X14']['sign'], 1)
        # Directly draw the share of the second group. The two exact
        # contrasts differ by 1 - 0.3 - 0.7 = 2**-54.
        rng = np.random.Generator(np.random.PCG64(261365))
        share = rng.integers(2, size=(100000, 2)).mean(axis=1)
        ref = np.std(share, ddof=1) * 2**-54
        self.assertAlmostEqual(z['long.O-X14']['se'] / ref, 1., places=10)

    def test_zero_mass_even_when_all_constant(self):
        empty_draw = (np.zeros((1, 21)), [1], [0], 3)
        full = (np.ones((1, 21)), [1], [0], 1)
        with self.assertRaisesRegex(ValueError, 'zero-mass'):
            f.family(empty_draw, full)
        with self.assertRaisesRegex(ValueError, 'zero-mass'):
            f.family(full, empty_draw)

    def test_bad_inputs(self):
        a = np.zeros((2, 21))
        for table in (a[:0], a[:, :-1], a[0], a - 1., a + 2., a + np.nan, a + np.inf):
            with self.assertRaises(ValueError):
                f.per_request(table)
        for flags in (a, a.astype(int), np.zeros(21, bool)):
            with self.assertRaises(ValueError):
                f.bounds(a, flags)
        for w in ([0, 1], [-1, 1], [1, np.nan], [1, np.inf], [1]):
            with self.assertRaises(ValueError):
                f.summary(a, w)
        good = (a, [1, 1], [0, 1], 2)
        for ids, total in (([1, 2], 2), ([-1, 0], 2), ([0., 1.], 2), ([1], 2), ([0, 1], 2.5),
                           ([0, 0], 0), ([True, False], 2), ([0, 0], True)):
            with self.assertRaises(ValueError):
                f.family(good, (a, [1, 1], ids, total))


if __name__ == '__main__':
    unittest.main()
