"""Source selection from scores alone, before observing any new answers."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

import preview_only as blind
import verify_selection as v


class Selection(unittest.TestCase):
    def test_visible_polarity(self):
        # A tie selects the first image for either visible polarity.
        self.assertEqual(blind.cues([[-1., -2.], [-2., -1.], [0., 0.]], False),
                         [0, 1, 1, 0, 0, 0])
        # The Yes logits alone would get the first question wrong.
        self.assertEqual(blind.cues([[[5, 4], [3, -1]]], True), [1, 0])

    def test_pair_and_ties(self):
        got = blind.retrieve([[-2., -1., -1.], [-1., -3., -2.]])
        self.assertEqual(got, dict(pairs=[[1, 2, 0], [0, 2, 0]], plurality=0))
        self.assertEqual(blind.retrieve([[-1., -2., 0.]])['pairs'], [[0, 2, 1]])
        for case in ([[False, 0]], [[-1, 1]], [[0., float('nan')]],
                     [[0., 0.], [0., 0., 0.]], [[-1.]], []):
            with self.assertRaises(ValueError):
                blind.retrieve(case)

    def test_whitelist(self):
        fields = dict(pheval3=[[[1, 2], [1, 1]]], pceval3=[[-1., -2.]],
                      rktrain3=[[-3., -4.]])
        scans = {k: [dict(scores=[[-2., -1.]], targets=[[1]], solutions=['A'])]
                 for k in v.ORDER}
        x = v.strip(fields, [[-3., -3.]], scans)
        altered = deepcopy(scans)
        for k in v.ORDER:
            altered[k][0].update(targets=[[-90]], solutions=[None], extra='anything')
        self.assertEqual(v.encode(x), v.encode(v.strip(fields, [[-3., -3.]], altered)))
        y = v.isolated(x)
        self.assertEqual(y, blind.decide(x))
        self.assertEqual(y['long'], [dict(pairs=[[0, 1, 1]], plurality=1)])
        with self.assertRaises(ValueError):
            blind.decide(dict(x, targets=[[0]]))
        z = deepcopy(x)
        z['external'][0][0] = {'scores': [-1, -2], 'winner': 1}
        with self.assertRaises(ValueError):
            blind.decide(z)

    def test_plans(self):
        scores = v.payload()
        result = v.isolated(scores)
        record = json.loads(v.RECORDED.read_bytes())
        self.assertEqual(v.measure(scores, result), record)
        self.assertEqual(record['total'], 6091)
        wrong = deepcopy(result)
        wrong['external'][0]['pairs'][0][2] ^= 1
        self.assertNotEqual(record['joint'], sha256(v.encode(wrong)).hexdigest())
        with self.assertRaises(AssertionError):
            v.measure(scores, wrong)

    def test_strip_all_document_labels(self):
        scans = v.read('transfer/physical')
        expected = v.payload()
        for k in v.ORDER:
            for display in scans[k]:
                # Drop every other field, including all target lists and IDs.
                scores = display['scores']
                display.clear()
                display['scores'] = scores
        stripped = v.strip(v.read('cue_scores'), v.read('preview'), scans)
        self.assertEqual(v.encode(stripped), v.encode(expected))
        self.assertEqual(v.isolated(stripped), v.isolated(expected))
        # With no other field available, reverse a strict preference.
        pair = stripped['pages'][0]
        self.assertNotEqual(*pair)
        pair.reverse()
        alt = v.isolated(stripped)
        original = v.isolated(expected)
        self.assertEqual(alt['pages'][0], 1 - original['pages'][0])
        alt['pages'][0] = original['pages'][0]
        self.assertEqual(alt, original)

    def test_all_retrospective_sources(self):
        plan = v.isolated(v.payload())
        for size in ('3', '7'):
            for name, path in [('photos', 'rates/kheval'), ('test', 'rates/kceval'),
                               ('receipts', 'receipts/rktrain'), ('pages', 'rates/kdeval')]:
                rows = v.read(path + size)['examples']
                self.assertEqual(plan[name], [row['slot'] for row in rows])


if __name__ == '__main__':
    unittest.main()
