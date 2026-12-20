"""The basic grade cancels exactly when two choices of the copied image are compared."""
from pathlib import Path
import runpy
import unittest

from analysis import copy_orientation as x


class Mirror(unittest.TestCase):
    def test_reversal(self):
        helpers = runpy.run_path(str(Path(__file__).with_name('test_history_transfer.py')))
        p, put = helpers['panel'](), helpers['put']
        p.slot[[1, 3, 5, 7]] = 1
        put(p, 96, 'U0', [0, 2, 3, 4, 5])
        put(p, 96, 'copyU0', [0, 4, 5, 7, 9])
        put(p, 96, 'copyU0', [1, 3, 4, 7], slot=1)
        put(p, 96, 'copyU0', [3], 'tie', slot=1)
        put(p, 96, 'copyU0', [2], 'cap', slot=1)
        mask = p.rows < 8
        v = x.counts(p, 96, 'score', mask)
        self.assertEqual(v, dict(n=8, selected=5, opposite=3, baseline=5, selected_only=3,
                                 opposite_only=1, net=2, lo=0, hi=2, selected_vs_b=0, opposite_vs_b=-2))
        put(p, 96, 'U0', slice(8), 'tie')
        self.assertEqual(x.counts(p, 96, 'score', mask), v)
        p.slot = 1-p.slot
        p.memo.clear()
        w = x.counts(p, 96, 'score', mask)
        self.assertEqual([w['net'], w['lo'], w['hi']], [-2, -2, 0])
        self.assertEqual(x.counts(p, 96, 'literal', mask)['net'], 0)
        self.assertEqual(x.counts(p, 384, 'score', mask)['net'], 0)


if __name__ == '__main__':
    unittest.main()
