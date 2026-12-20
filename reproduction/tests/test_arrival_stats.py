"""Synthetic cohorts with the registered sizes. No serialized inputs or model dependencies."""
from collections import Counter
from itertools import product
import json
import unittest

try:
    import numpy as np
    from analysis import arrival_policy as p, arrival_intervals as ci, arrival_stats as stats
except ModuleNotFoundError as e:
    if e.name != 'numpy':
        raise
    np = None


def sizes(panel):
    if panel == 'window':
        return [(i//2, 4) for i in range(238)]
    if panel == 'triple':
        counts = [10, 11, 12, 15, 11, 6, 6, 3, 3, 1, 2]
        return list(enumerate(n for n, count in enumerate(counts, 1) for _ in range(count)))
    repeated = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 17]
    counts = [30, 37, 21, 18, 24, 11, 6, 9, 2, 5, 1, 1, 1]
    rows = [n for n, size in zip(repeated, counts, strict=True) for _ in range(size)]
    # Five singleton galleries share a unit with one or more contributing galleries.
    return sorted([(i % 160, n) for i, n in enumerate(rows)]
                  + [(i, 1) for i in list(range(160, 173))+list(range(5))])


def synthetic(panel):
    m = 3 if panel == 'triple' else 2
    paired = panel == 'window'
    plan = sizes(panel)
    totals = Counter()
    for group, n in plan:
        totals[group] += n
    fixtures = []
    for j, (g, n) in enumerate(plan):
        display = j % 2 if paired else 0
        widths = {384, 576, 768}
        if not paired:
            widths.add(480)
            a, r = divmod(384//m, n)
            widths.update(384+m*u for u in (a, a+(r > 0)))
        arms = [k+str(slot) for k in ('one', 'ratio') for slot in range(m)]
        arms += ['b'+str(v) for v in sorted(widths)]
        if panel != 'double':
            arms.append('dense')
        questions = []
        for i in range(n):
            duplicate = False if paired else (
                j == 10 and i < 2 if m == 3 else i == 0 and j < 3)
            target = i//2 ^ display if paired else (j+i) % m
            targets = [target]
            if duplicate:
                targets.append(target if paired else (target+1) % m)
            readers = {}
            for reader, shift in zip(('3', '7', 's'), (1, 11, 29), strict=True):
                calls = {}
                for arm_idx, key in enumerate(arms):
                    z = j*17+i*31+shift*7+arm_idx*23
                    reserved, blank = int(z % 41 == 1), int(z % 41 == 3)
                    cap, first = int(z % 107 == 0), int(z % 83 == 0)
                    tie = int(first or z % 37 == 0)
                    rows = []
                    for r in range(len(targets)):
                        a = 0. if (reserved or blank) else (1., .5, 0., .75, 0.)[(z+r) % 5]
                        b = (1. if r == 0 else 0.) if reserved else a
                        rows.append([a, b, 32 if cap else 1+z % 32, cap, first, tie, reserved, blank])
                    calls[key] = rows
                readers[reader] = dict(reader_text=12+i+shift, calls=calls)
            large = (g+i+i//2+display) % m
            if paired and (g+i) % 13 == 0:  # symmetric selector tie goes to slot zero in both orders
                large = 0
            questions.append(dict(targets=targets, readers=readers, selector_text=m*(13+i),
                                  small=(g+2*i+display) % m, large=large))
        outside = [] if paired else [(j+k) % m for k in range(32)]
        fixtures.append(dict(group=g, gallery=j, display=display, mass=n/totals[g], outside=outside,
                             collision=None if paired else 27, outside_text=[m*(14+i) for i in range(len(outside))],
                             questions=questions))
    return fixtures


def direct(panel, gallery, metric):
    """Compare one cell to signed averages of raw reference rows and independent donors."""
    questions = gallery['questions']
    n = len(questions)
    m = 3 if panel == 'triple' else 2
    def grade(i, key):
        rows = questions[i]['readers']['3']['calls'][key]
        raw = [row[int(metric.startswith('literal'))] for row in rows]
        return sum(v == 1 if metric.endswith('exact') else v for v in raw)/len(raw)
    z = np.array([[grade(i, 'ratio'+str(j)) for j in range(m)] for i in range(n)])
    choices = [q['large'] for q in questions]
    C = np.mean([z[i, h] for i, h in enumerate(choices)])
    O = np.mean([z[i, h] for i in range(n) for j, h in enumerate(choices) if j != i])
    Z = z.mean()
    if panel == 'window':
        def first(a, b):
            return sum(z[i, choices[j]] for i in (a, b) for j in (a, b))/4
        H = (first(0, 1)+first(2, 3))/2
        M = (first(0, 2)+first(1, 3)+first(0, 3)+first(1, 2))/4
        base = sum(grade(i, 'b384') for i in range(n))/n
        return {'H-M': H-M, 'C-Z': C-Z, 'S-Z': 2*H-C-Z, 'X-Z': 2*M-C-Z,
                'H-discard': H-(C+base)/2, 'M-discard': M-(C+base)/2}
    outside = gallery['outside']
    U = z[:, outside].mean()
    U31 = z[:, outside[:27]+outside[28:]].mean()
    return {'T': C-Z, 'R': O-Z, 'Q': C-O, 'R-Q': 2*O-C-Z, 'A': U-Z, 'D': O-U,
            'D-Q': 2*O-C-U, 'C-U': C-U, 'A31': U31-Z, 'D31-Q': 2*O-C-U31}


def contains(interval, x):
    if interval is None:
        return False
    low = x > interval['lo'] or (x == interval['lo'] and interval['include_lo'])
    high = x < interval['hi'] or (x == interval['hi'] and interval['include_hi'])
    return low and high


@unittest.skipUnless(np is not None, 'requires numpy')
class ArrivalStats(unittest.TestCase):
    def test_flags_and_reference_means(self):
        first = [.5, .5, 32, 0, 0, 1, 0, 0]
        second = [1., 1., 32, 0, 0, 1, 0, 0]
        a = stats.boxes([first, second])
        self.assertEqual(a[0].tolist(), [.75, .75, .75, 0, 1])
        self.assertEqual(a[1].tolist(), [.5, .5, .5, 0, 1])
        b = stats.boxes([[0., 1., 5, 0, 1, 1, 1, 0], [0., .75, 5, 0, 1, 1, 1, 0]])
        self.assertEqual(b[:, 0].tolist(), [0, 0, .875, .5])
        self.assertTrue(np.all(b[:, 1:] == [0, 1, 0, 1]))
        c = stats.boxes([[0., 0., 32, 1, 0, 0, 0, 1]])
        self.assertTrue(np.all(c[:, 1:] == [0, 1, 0, 1]))
        for rows in ([], [first, [1., 1., 31, 0, 0, 1, 0, 0]],
                     [[1., 1., 5, 1, 0, 0, 0, 0]], [[1., 0., 5, 0, 1, 0, 0, 0]]):
            with self.assertRaises(AssertionError):
                stats.boxes(rows)

    def test_conditional_calibration_all_small_draws(self):
        values = np.array([[.75, .25, .5], [-.5, .75, .5], [.25, -.25, .5]])
        weights = np.array([.25, .5, 1.])
        matrix = np.repeat((values*weights[:, None])[:, :, None], 5, axis=2)
        matrix[:, :, 1] -= .125*weights[:, None]
        matrix[:, :, 3] -= .25*weights[:, None]
        samples = np.array(list(product(range(3), repeat=3)))
        counts = np.stack([np.bincount(s, minlength=3) for s in samples])
        actual = ci.analyze(matrix, weights, counts, ['a', 'b', 'constant'], 9)
        center = np.average(values, weights=weights, axis=0)
        estimates = np.stack([np.average(values[idx], axis=0, weights=weights[idx]) for idx in samples])
        se = estimates.std(axis=0, ddof=1)
        ref = np.quantile(np.abs((estimates[:, :2]-center[:2])/se[:2]).max(1), .95)
        self.assertAlmostEqual(actual['critical'], ref)
        self.assertEqual((actual['planned'], actual['varied']), (3, 2))
        for j, key in enumerate(('a', 'b')):
            item = actual['scores'][key]
            self.assertAlmostEqual(item['se'], se[j])
            self.assertAlmostEqual(item['sim_lo'], center[j]-ref*se[j])
            self.assertAlmostEqual(item['sim_hi'], center[j]+ref*se[j])
            self.assertAlmostEqual(item['adverse'], center[j]-.125)
            self.assertAlmostEqual(item['adverse_any'], center[j]-.25)
        self.assertNotIn('sim_lo', actual['scores']['constant'])
        self.assertEqual(actual['scores']['constant']['direction'], 'unresolved')
        constant = ci.analyze(matrix[:, 2:], weights, counts, ['constant'], 9)
        self.assertIsNone(constant['critical'])
        self.assertEqual(constant['varied'], 0)

    def test_reversal_requires_the_same_comparator(self):
        states = [dict(sim_lo=.01, sim_hi=.05), dict(sim_lo=-.05, sim_hi=-.01),
                  dict(sim_lo=0., sim_hi=0.), dict(est=1.)]
        rivals = ('b576', 'short', 'widen')
        labels = ['H-M']+[k+'-'+b for k in ('H', 'M') for b in rivals]
        for row in product(range(4), repeat=7):
            scores = {k: states[j] for k, j in zip(labels, row, strict=True)}
            d = ci.decision('pairing', scores)
            for i, key in enumerate(rivals):
                self.assertEqual(d['reversal'][key], row[0] == row[1+i] == 0 and row[4+i] == 1)
            self.assertEqual(d['reversal_best'], row[:4] == (0, 0, 0, 0) and 1 in row[4:])
        labels = ['T', 'R-Q', 'C-U', 'D-Q', 'D']
        for row in product(range(4), repeat=5):
            d = ci.decision('exchange', {k: states[j] for k, j in zip(labels, row, strict=True)})
            self.assertEqual(d['majority_Z'], row[:2] == (0, 0))
            self.assertEqual(d['majority_U'], row[2:4] == (0, 0))
            self.assertEqual(d['partner_over_U'], row[4] == 0)

    def test_mixture_open_boundaries_and_missing_limits(self):
        for m, h in product((None, -.5, -.25, 0., .25, .5), repeat=2):
            interval = ci.positive_region(m, h)
            for k in range(17):
                x = k/16
                if m is None and x < 1 or h is None and x > 0:
                    expected = False
                else:
                    expected = (m or 0.)*(1-x)+(h or 0.)*x > 0.
                self.assertEqual(contains(interval, x), expected, (m, h, x))
        regions = ci.mixture(dict(sim_lo=.25, sim_hi=.75), dict(sim_lo=-.75, sim_hi=-.25))
        self.assertEqual(regions['positive'], dict(lo=.75, hi=1., include_lo=False, include_hi=True))
        self.assertEqual(regions['negative'], dict(lo=0., hi=.25, include_lo=True, include_hi=False))

    def test_reversal_through_the_complete_calibration(self):
        data = synthetic('window')
        for g in data:
            success = .75 if g['group'] % 2 else 1.
            for i, q in enumerate(g['questions']):
                target = (i//2) ^ g['display']
                q.update(large=target, small=target ^ int(i == 3))
                for reader, record in q['readers'].items():
                    for key in record['calls']:
                        if key.startswith('ratio'):
                            score = success*int(key == 'ratio'+str(target))
                        elif key.startswith('one'):
                            score = int(key == 'one'+str(target))
                        else:
                            score = 1. if reader == '7' and key == 'b576' else .625
                        record['calls'][key] = [[score, score, 3, 0, 0, 0, 0, 0]]
        panels = stats.report('window', data)['panels']
        result = panels['default.score']['pairing']
        # Ratio gives H=success, M=success/2, short=3*success/4.
        d = result['decisions']
        self.assertTrue(d['3.ratio']['reversal_best'])
        self.assertTrue(all(d['3.ratio']['reversal'].values()))
        self.assertTrue(d['7.ratio']['reversal']['widen'])
        self.assertFalse(d['7.ratio']['reversal']['b576'])
        self.assertFalse(d['7.ratio']['reversal_best'])
        # A positive constant difference has no simultaneous lower limit.
        self.assertEqual(result['scores']['3.one.H-M']['est'], .5)
        self.assertNotIn('sim_lo', result['scores']['3.one.H-M'])
        self.assertFalse(d['3.one']['H_over_M'])
        self.assertFalse(any(d['3.one']['reversal'].values()))
        # The two balanced controls have exact score zero. M still loses to
        # short, so the reversal against the best fixed comparator survives.
        exact = panels['default.exact']['pairing']['decisions']['3.ratio']
        self.assertEqual(exact['reversal'], dict(b576=False, short=True, widen=False))
        self.assertTrue(exact['reversal_best'])

    def test_fail_closed(self):
        data = synthetic('triple')
        for panel, galleries in [('invalid', data), ('triple', data[:-1]), ('double', data), ('window', [])]:
            with self.assertRaises((ValueError, AssertionError)):
                stats.report(panel, galleries)
        a = data[0]
        with self.assertRaises(ValueError):
            stats.report('triple', [dict(a, mass=.5), *data[1:]])
        for patch in ({'gallery': 1}, {'group': -1}, {'collision': 14}, {'outside': [0]*31}):
            with self.assertRaises(AssertionError):
                stats.report('triple', [dict(a, **patch), *data[1:]])
        del a['questions'][0]['readers']['s']['calls']['one2']
        with self.assertRaises(AssertionError):
            stats.report('triple', data)

    def check_json(self, r):
        if isinstance(r, dict):
            for k, v in r.items():
                self.assertIs(type(k), str)
                self.check_json(v)
        elif isinstance(r, list):
            for v in r:
                self.check_json(v)
        else:
            self.assertIn(type(r), (type(None), str, bool, int, float))

    def check_direct(self, panel, galleries, metric, row):
        family = row['pairing' if panel == 'window' else 'exchange']
        num = len(family['group_mass'])
        weights = np.zeros(num)
        totals = {}
        for g in galleries:
            if len(g['questions']) == 1:
                continue
            group, mass = g['group'], g['mass']
            weights[group] += mass
            for key, v in direct(panel, g, metric).items():
                label = '3.ratio.'+key
                totals.setdefault(label, np.zeros(num))[group] += mass*v
                if panel == 'window' and label in family['scores']:
                    self.assertAlmostEqual(family['by_display'][str(g['display'])][label]['values'][group], v)
        np.testing.assert_allclose(weights, family['group_mass'], atol=1.e-12, rtol=0)
        for label, v in totals.items():
            if label in family['scores']:
                np.testing.assert_allclose(v, family['totals'][label], atol=1.e-12, rtol=0)
                actual = family['scores'][label]['est']
            else:
                actual = row['descriptive'][label]['est']
            self.assertAlmostEqual(actual, v.sum()/weights.sum())

    def check_families(self, panel, row):
        expected = {'double': {'exchange': 48}, 'triple': {'exchange': 48, 'policies': 42},
                    'window': {'pairing': 60}}[panel]
        seed, units = {'double': (261279, 173), 'triple': (261280, 80), 'window': (261281, 119)}[panel]
        samples = np.random.default_rng(seed).integers(units, size=(10000, units))
        for key, n in expected.items():
            family = row[key]
            self.assertEqual((family['seed'], family['planned'], family['draws']), (seed, n, 10000))
            self.assertEqual(len(family['scores']), n)
            weight = np.array(family['group_mass'])
            self.assertEqual(len(weight), units)
            den = weight[samples].sum(1)
            np.testing.assert_allclose(family['mass_range'], [den.min()/units, den.max()/units])
            maxima = np.zeros(len(den))
            varied = 0
            for label, totals in family['totals'].items():
                v = family['scores'][label]
                raw = np.array(totals)
                center = raw.sum()/weight.sum()
                draw = raw[samples].sum(axis=1)/den
                se = draw.std(ddof=1)
                self.assertAlmostEqual(v['est'], center)
                self.assertAlmostEqual(v['se'], se)
                self.assertLessEqual(v['adverse_any'], v['adverse']+1.e-12)
                self.assertLessEqual(v['adverse'], center+1.e-12)
                self.assertLessEqual(center, v['favorable']+1.e-12)
                self.assertLessEqual(v['favorable'], v['favorable_any']+1.e-12)
                if se > 1.e-12:
                    varied += 1
                    maxima = np.maximum(maxima, np.abs(draw-center)/se)
                else:
                    self.assertNotIn('sim_lo', v)
            self.assertEqual(family['varied'], varied)
            self.assertAlmostEqual(family['critical'], np.quantile(maxima, .95))

    def test_full_synthetic_cohorts(self):
        for panel, reads, inputs, references, active in [('double', 5817, 831, 834, 160),
                                                       ('triple', 4264, 344, 346, 70),
                                                       ('window', 7616, 952, 952, 119)]:
            data = synthetic(panel)
            r = stats.report(panel, data)
            self.check_json(r)
            self.assertEqual(r, json.loads(json.dumps(r, allow_nan=False)))
            design = r['design']
            self.assertEqual((design['inputs'], design['references'], design['eligible_groups']),
                             (inputs, references, active))
            self.assertEqual(design['selectors']['large']['calls'], inputs)
            self.assertEqual(design['fractions']['s']['384'], 384/405)
            self.assertEqual(design['fractions']['3']['384'], .5)
            self.assertEqual(design['selectors']['outside']['calls'], 0 if panel == 'window' else 32*len(data))
            self.assertEqual(set(r['metadata']), {'3', '7', 's'})
            for meta in r['metadata'].values():
                self.assertEqual(meta['physical']['calls'], reads)
                self.assertEqual(meta['ignored_calls'], 7671-5817 if panel == 'double' else 0)
            self.assertEqual(set(r['panels']), {'default.score', 'default.exact', 'literal.score', 'literal.exact'})
            for metric, row in r['panels'].items():
                self.check_direct(panel, data, metric, row)
                self.assertEqual(set(row['eligible']), set(p.CELLS))
                if panel != 'window':
                    self.assertNotIn('O', row['full']['3.ratio'])
                    self.assertIn('O', row['eligible']['3.ratio'])
                    self.assertGreater(design['selection']['full']['mixed_target'], 0)
                if panel == 'triple':
                    self.assertEqual(len(row['schedules']), 240)
                    for key in ('P', 'F'):
                        sites = sum(a[key]['cap']['sites'] for a in row['schedules']
                                    if a['reader'] == 's' and a['inputs'] > 1)
                        self.assertEqual(sites, row['charges']['raw']['s.one'][key]['visual'])
                if panel == 'window':
                    self.assertEqual(row['full'], row['eligible'])
                    self.assertEqual(row['charges']['weighted']['3.one']['H']['visual'], 576.)
                    for cell in p.CELLS:
                        for k, level in row['eligible'][cell].items():
                            self.assertAlmostEqual(level, (row['display0'][cell][k]+row['display1'][cell][k])/2)
            self.check_families(panel, r['panels']['default.score'])
            if panel == 'window':
                for g in data:
                    for q in g['questions']:
                        q['targets'] = [0]
                changed = stats.report(panel, data)
                self.assertNotEqual(design['selection'], changed['design']['selection'])
                self.assertEqual(r['panels'], changed['panels'])


if __name__ == '__main__':
    unittest.main()
