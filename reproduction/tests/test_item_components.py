"""Exhaustive small inputs and generated rows for the menu sensitivity table."""
import itertools
from pathlib import Path
import runpy
import unittest

import numpy as np

from analysis import item_components as ic


def exhaustive(values):
    total = sum(values)
    for n in range(len(values)):
        for dropped in itertools.combinations(range(len(values)), n):
            if total * sum(x for i, x in enumerate(values) if i not in dropped) <= 0:
                return n
    return None


class Items(unittest.TestCase):
    def test_minimum(self):
        for n in range(1, 6):
            for v in itertools.product(range(-2, 3), repeat=n):
                self.assertEqual(ic.erasure(v), exhaustive(v), v)

    def test_patterns(self):
        rows = list(itertools.product((0, 1), repeat=8))
        cases = []
        for r in rows:
            b, m, c, o, h, a, d, j = r
            gain = int(j > h)
            cases.append((a-d, (a-d)*gain, gain, gain*int(o > b),
                          int(r == (0,0,1,1,0,1,0,1)), int(r == (0,1,0,1,0,0,1,1))))
        for typ in (int, bool, np.uint8):
            z = np.asarray(rows, dtype=typ)
            np.testing.assert_array_equal(ic.count(z[:, :4], z[:, 4:]), cases)
        with self.assertRaises(AssertionError):
            ic.count(z[:, :4], z[:, 4:]+2)

    def test_disjoint_slots_and_whole_groups(self):
        helpers = runpy.run_path(str(Path(__file__).with_name('test_history_transfer.py')))
        p = helpers['panel']()
        # In slot zero the switch goes one way. In slot one it goes the other way.
        p.slot[8:24] = 1
        for grade, prefix, targets in [('score','I.',[0,1,9,10]), ('literal','II.',[17]),
                                       ('score','',[0,1,2,3,4,5,8,16,25])]:
            for slot in (0, 1):
                for k, t in zip((96,384), ('V0','U1') if not slot else ('U1','V0'), strict=True):
                    for tag in ('V1', t):
                        helpers['put'](p, k, tag, targets, grade, slot=slot, prefix=prefix)
        labels = [0,1,1,0] + [4]*182
        scopes = {'full':set(range(186)), 'small':{1,2}}
        out = ic.panel_counts(p, labels, scopes)
        self.assertEqual(len(out), 6)
        self.assertEqual([x['full']['A'] for x in out], [0,0,5,0,-1,0])
        self.assertEqual([x['full']['D'] for x in out], [0,0,5,0,-1,0])
        self.assertEqual([x['small']['reverse'] for x in out], [2,0,2,0,1,0])
        self.assertEqual([x['full']['common'] for x in out], [4,0,9,0,1,0])
        self.assertEqual([x['erase']['net'] for x in out], [0,0,1,0,1,0])
        self.assertEqual(out[2]['full']['forward'], 7)

    def test_partition(self):
        labels, parts = ic.partition(ic.hp.DATA)
        self.assertEqual(len(labels),186)
        self.assertEqual(len(parts['full']-parts['outside']),78)
        self.assertEqual(len(parts['isolated']),67)
        self.assertTrue(all(labels.count(labels[i])==1 for i in parts['isolated']))


if __name__ == '__main__':
    unittest.main()
