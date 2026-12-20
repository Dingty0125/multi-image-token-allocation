"""Exact flag assignments, grade selection and whole-pair masks."""
from itertools import product
from pathlib import Path
import runpy
import unittest

import numpy as np

from analysis import feature_copies as f


class FeatureCopies(unittest.TestCase):
    def test_bounds(self):
        for values in product((0, 1), repeat=4):
            for flags in product((0, 1), repeat=4):
                parts = [f.contrast([values[j]], [values[j+1]], [flags[j]], [flags[j+1]])
                         for j in (0, 2)]
                all_values = [a-b-c+d for a, b, c, d in product(*[(0, 1) if t else (x,)
                              for x, t in zip(values, flags, strict=True)])]
                expected = dict(lo=min(all_values), hi=max(all_values),
                                net=values[0]-values[1]-values[2]+values[3])
                self.assertEqual(f.reduction(*parts), expected)

    def test_contrast(self):
        for dtype in (bool, np.uint8, int):
            a = np.array([0, 1, 0, 1, 0], dtype=dtype)
            b = np.array([1, 1, 1, 0, 0], dtype=dtype)
            self.assertEqual(f.contrast(a, b, b, a),
                             dict(intact_only=1, copies_only=2, net=-1, lo=-3, hi=2))
        for bad in ([], [0, 0], [3], [-1]):
            with self.assertRaises(AssertionError):
                f.contrast([1], bad, [1], [0])

    def test_slots_and_flags(self):
        helper = runpy.run_path(str(Path(__file__).with_name('test_history_transfer.py')))
        p, put = helper['panel'](), helper['put']
        p.meta = {'group': np.arange(f.hp.N) // 8}
        p.slot[8:16] = 1
        put(p, 96, 'V0', [4, 8, 9, 10, 19], slot=1)
        put(p, 96, 'V0', [0, 1], slot=0)
        put(p, 96, 'copyV0', [9, 11], slot=1)
        put(p, 96, 'V0', [12], 'cap', slot=1)
        put(p, 384, 'copyV0', [13], 'tie', slot=1)
        put(p, 384, 'altV0', [8, 9], slot=1)
        put(p, 384, 'F0', [8, 9], 'literal', slot=1)
        put(p, 384, 'U0', [8, 9, 10], slot=0)
        z = f.compare(p, 'score', False, 'V', 0, {0, 1})
        self.assertEqual(z['reduction'], dict(net=3, lo=3, hi=5))
        self.assertEqual(z['levels']['384']['versus_copies']['altV0'], 2)
        self.assertEqual(f.compare(p, 'score', True, 'V', 0, {0, 1})['reduction']['net'], 1)
        self.assertEqual(f.compare(p, 'literal', False, 'V', 0, {1})['levels']['384']['counts']['F0'], 2)
        for flip in (True, False):
            self.assertEqual(f.compare(p, 'score', flip, 'U', 0, {1})['reduction']['net'], -3)
        self.assertEqual(f.compare(p, 'score', False, 'V', 1, {0, 1})['reduction']['net'], 0)


if __name__ == '__main__':
    unittest.main()
