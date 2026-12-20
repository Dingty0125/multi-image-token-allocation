"""Test grade partitions, unequal membership and the limited flag fields in run I."""
from pathlib import Path
import runpy
import unittest

import numpy as np

from analysis import history_strings as s


class Strings(unittest.TestCase):
    def test_partitions(self):
        u = np.arange(s.hp.N)
        a, b, mask = (u % 2 == 0), ((u // 2) % 2 == 0), u < 12
        changed = (a ^ b) | (u < 5)
        z = s.partition(a, b, changed, mask)
        self.assertEqual(z, dict(n=12, different=9, m_only=3, c_only=3, both_right=2, both_wrong=1))
        with self.assertRaises(AssertionError):
            s.partition(a, b, a & b, mask)

    def test_membership(self):
        helper = runpy.run_path(str(Path(__file__).with_name('test_history_transfer.py')))
        p, put = helper['panel'](), helper['put']
        for k in s.hp.WIDTHS:
            put(p, k, 'V1', [0, 1, 2], prefix='I.')
            put(p, k, 'V1', [1, 2, 3, 4], prefix='II.')
            put(p, k, 'V1', [2, 3, 4, 5, 6], slot=1)
        put(p, 384, 'U0', [1], 'first', prefix='I.')
        for field in ('text', 'tokens'):
            put(p, 96, 'U1', [0, 1, 3, 4], field, prefix='II.')
        put(p, 96, 'U1', [1, 3], prefix='II.')
        put(p, 96, 'V0', [4], prefix='II.')
        put(p, 96, 'V0', [2], 'tie', prefix='II.')
        for flip in (False, True):
            scopes = list(s.anchors(p, 'score', flip))
            z = s.arm(p, 'score', flip, 'expanded', 96, scopes)
            self.assertEqual(z['current']['both']['n'], 5 if flip else 0)
            if flip:
                self.assertEqual(z['expanded']['all']['different'], 0)
            else:
                self.assertEqual(z['expanded']['both']['c_only'], 1)
                self.assertEqual(z['expanded']['both']['m_only'], 2)
                self.assertEqual(z['initial']['both']['clear']['n'], 1)
                self.assertEqual(z['initial']['both']['clear']['both_wrong'], 1)
                self.assertEqual(z['initial']['low']['clear']['n'], 2)
                self.assertEqual(z['initial']['both']['different'], 2)
            prior = s.arm(p, 'score', flip, 'initial', 96, scopes)
            self.assertNotIn('tokens', prior['current']['all']['other_changes'])
            self.assertIn('tokens', z['current']['all']['other_changes'])


if __name__ == '__main__':
    unittest.main()
