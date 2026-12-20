"""Known request histories and adversarial sensitivity for the supplementary counts."""
import json
from itertools import product
import unittest
import numpy as np
from analysis import history_panel as p
from analysis import history_paths as paths
from analysis import history_transfer as h


def panel():
    z = p.Panel.__new__(p.Panel)
    z.model = '7'
    z.columns = p.layout()
    z.loc = {key: j for j, key in enumerate(z.columns)}
    z.rows = np.arange(p.N)
    z.slot = np.zeros(p.N, np.int64)
    z.memo = {}
    z.fields = {t: np.zeros((p.N, len(z.columns)), np.int64) for t in p.FIELDS}
    return z


def put(q, k, tag, rows, field='score', value=1, slot=0, prefix=''):
    q.fields[field][rows, q.loc[p.name(prefix, k, slot, tag)]] = value


class HistoryLinks(unittest.TestCase):
    def test_all_tables_and_flags(self):
        q = panel()
        targets = [(0, 0, 1, 1, 0, 1, 0, 1), (0, 1, 0, 1, 0, 0, 1, 1)]
        trials = list(product((0, 1), repeat=8))
        flags = np.random.default_rng(12345).integers(0, 2, size=(256, 8))
        flags[trials.index(targets[0])] = 0
        for j, (width, tag) in enumerate(product(p.WIDTHS, p.BASIC)):
            put(q, width, tag, slice(256), value=[e[j] for e in trials])
            put(q, width, tag, slice(256), field='tie', value=flags[:, j])
        block = h.joint(q, 'score', False)
        check = h.anchored(block, block)
        self.assertEqual(check['matrix'], np.ones((4, 4), int).tolist())
        self.assertEqual(check['signed_change'], 0)
        # Compare with every regrading consistent with the individual flags.
        for i, (values, free) in enumerate(zip(trials, flags, strict=True)):
            allowed = [x for x in trials if all(f or a == b for f, a, b in zip(free, values, x, strict=True))]
            for key, target in zip(['forward', 'reverse'], targets, strict=True):
                observed, certain, possible = block['special'][key]
                self.assertEqual(observed[i], values == target)
                self.assertEqual(certain[i], allowed == [target])
                self.assertEqual(possible[i], target in allowed)
        self.assertEqual(check['clear_matrix'][1][2], 1)

    def test_patterns(self):
        q = panel()
        for j, tag in enumerate(('UU', 'UV', 'VU', 'VV')):
            put(q, 96, tag + '0', slice(16), value=[(i >> (3 - j)) & 1 for i in range(16)])
        put(q, 96, 'hideU0', [10, 12])
        put(q, 96, 'hideV0', [3])
        put(q, 96, 'UV0', [10], field='tie')
        put(q, 96, 'hideU0', [12], field='cap')
        mask = np.arange(p.N) < 16
        a = h.cache_grid(q, 'score', False, mask, mask, 96, '0')
        self.assertEqual(a['all'], [1] * 16)
        self.assertEqual(sum(a['clear']), 15)
        self.assertEqual([i for i, n in enumerate(a['clear_agreement']) if n], [0, 2, 3, 4, 6])
        self.assertTrue(all(c <= m for c, m in zip(a['clear_agreement'], a['agreement'], strict=True)))
        for name, expected in [('nonvisual_U', (0, 1, 0)), ('nonvisual_V', (1, 0, 0)),
                               ('visual_U', (1, 1, 0)), ('visual_V', (1, 1, 1))]:
            row = a['splits'][name]
            self.assertEqual(row['compact']['observed']['requests'], 1)
            self.assertEqual((row['compact']['clear']['requests'], row['agreement']['observed']['requests'],
                              row['agreement']['clear']['requests']), expected)
        # A flag in a hybrid is irrelevant for the history witness itself.
        events = h.at_setting(q, 'score', False, mask, mask, 96, '0')
        self.assertEqual(np.flatnonzero(events['history', 'forward'][1]).tolist(), [10])
        self.assertEqual(np.flatnonzero(events['history', 'reverse'][1]).tolist(), [3])

    def test_links_and_orientation(self):
        q = panel()
        # Make initial switches on 0,1,2. The new gain persists at 0 and 1 but only 0 switches.
        for prefix, rows, switch in [('I.', [0, 1, 2], [0, 1, 2]), ('II.', [0], [0]), ('', [0, 1], [0])]:
            for k in p.WIDTHS:
                put(q, k, 'V1', rows, prefix=prefix)
            put(q, 96, 'V0', switch, prefix=prefix)
            put(q, 384, 'U1', switch, prefix=prefix)
        for slot, rows in [(0, [0, 8]), (1, [0, 9, 16])]:
            put(q, 96, 'V0', rows, slot=slot)
            put(q, 96, 'rotateV0', rows, slot=slot)
        put(q, 96, 'rotateV0', [9], field='cap', slot=1)
        put(q, 384, 'copyU1', [0])
        put(q, 384, 'VV1', [1])
        put(q, 96, 'V0', 1, field='tie')
        q.fields['text'][:] = q.fields['score']
        q.fields['tokens'][:] = q.fields['score']
        put(q, 96, 'U1', 1, field='text', value=2)
        put(q, 96, 'U1', 1, field='tokens', value=2)
        trial = h.analyze(q)
        json.dumps(trial, allow_nan=False)
        result = trial['grades']['score']
        union = result['union']['full']['predicted.forward']
        self.assertEqual(union['observed'], dict(requests=4, pairs=3))
        self.assertEqual(union['clear'], dict(requests=3, pairs=3))
        take = result['predicted']
        link = take['persistence']['forward']['overlap']['initial.current']
        for key in ('retained', 'stay_but_change', 'disappear_from_gains'):
            self.assertEqual(link[key]['requests'], 1)
        copy = take['probes']['initial']['forward']['copy']
        self.assertEqual(copy['matrix'], [[2, 1], [0, 0]])
        self.assertEqual(copy['intact_by_replacement'], [[2, 0, 0, 0], [0]*4, [0]*4, [0, 1, 0, 0]])
        self.assertEqual(copy['clear_intact_by_replacement'], [[1, 0, 0, 0], [0]*4, [0]*4, [0, 1, 0, 0]])
        self.assertEqual(copy['clear_matrix'], copy['matrix'])
        self.assertEqual(take['probes']['current']['forward']['intact']['matrix'], [[0, 0], [0, 1]])
        event = take['detail']['common']['responses']['96']['U1.V0']
        self.assertEqual(event['changed_wrong']['observed']['requests'], 1)
        self.assertEqual(event['minus']['observed']['requests'], 1)
        self.assertEqual(event['changed']['observed']['requests'], 2)

    def test_independent_original_accounting(self):
        q = panel()
        rng = np.random.default_rng(69354)
        q.slot = rng.integers(0, 2, p.N)
        score = rng.integers(0, 2, size=q.fields['score'].shape)
        for field in ('text', 'tokens', 'score', 'literal'):
            q.fields[field][:] = score
        for field in ('cap', 'first', 'tie'):
            q.fields[field][:] = rng.random(size=score.shape) < 0.07
        old = paths.analyze(q)
        new = h.analyze(q)
        for flip in h.DIRECTIONS:
            base = old[flip]['score']
            add = new['grades']['score'][flip]
            for src in h.HISTORY:
                for anchor in h.HISTORY:
                    expected = base['histories'][src]['anchors'][anchor]['both']
                    z = add['transitions'][src][anchor]
                    self.assertEqual(4 * z['signed_change'], expected['effects']['delta']['units'])
                    self.assertEqual(z['common']['requests'], expected['requests'])
            for context in ('full', 'common'):
                for item, row in add['detail'][context]['union'].items():
                    query = item.replace('tail.', 'any_tail.') + '.union.any'
                    self.assertEqual(row, base[context][query])
