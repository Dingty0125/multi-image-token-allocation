"""Descriptive, display-level bounds on invented outcomes only."""
import itertools
import unittest
from fractions import Fraction as F

try:
    from analysis.batch_winners import choose, one
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    choose = one = None


@unittest.skipIf(choose is None, 'NumPy is required')
class OnePage(unittest.TestCase):
    def test_slot_ties(self):
        # First occurrence differs from the earliest tied physical index.
        self.assertEqual(choose([[0, 0, 5], [1, 1, 0]]), ((2, 0), 0, 2))
        self.assertEqual(choose([[0, 2], [1, 1], [0, 3]]), ((1, 0, 1), 1, 1))
        for a in ([], [[1]], [[0, 1], [1]], [[float('nan'), 2]]):
            with self.assertRaises(ValueError):
                choose(a)

    def test_link_matters(self):
        w = F(1, 4)
        ok, no = (0, 1, 0, 0, w), (0, 0, 0, 0, w)
        a = one([0, 0, 1, 1], 0, 2, [ok, ok, no, no])[2]
        b = one([0, 0, 1, 1], 0, 2, [ok, no, ok, no])[2]
        self.assertEqual((a['G'], a['L']), (b['G'], b['L']))
        self.assertEqual((a['R_star'], b['R_star']), (0, w))

    def test_coverage_is_not_average_score(self):
        # X14 recovers part of O's gains, also making an unrelated correction.
        w = F(1, 3)
        miss = [(0, F(3, 4), F(1, 2), 1, w), (0, 0, 1, 1, w)]
        hits = [(1, 1, 1, 1, w)] * 2
        c, _, v = one([1, 1, 0, 0], 0, 2, miss+hits)
        self.assertEqual(c['positive_slots'], 0)
        self.assertEqual(v['L'], 0)
        self.assertEqual(v['R_X'], w/4)
        self.assertLess(v['miss_delta'], 0)

    def test_reject_wrong_pair_and_truncated_arm_list(self):
        from pathlib import Path
        import runpy
        from analysis.batch_winners import shared
        build = runpy.run_path(str(Path(__file__).with_name('test_fetch_application.py')))['fixture']
        obj, table = build()
        row = table['long'][0]['records'][0]
        order = row['ordered'].copy()
        row['ordered'] = [order[row['winner']]]*2
        with self.assertRaises(AssertionError):
            shared(obj, table, 'long', {})
        row['ordered'] = order
        row['answers'].pop()
        with self.assertRaises(AssertionError):
            shared(obj, table, 'long', {})

    def test_equivalence(self):
        """Enumerate every slot choice and all reuse actions on three small input records."""
        configs = [(0, 1, 0, 0), (0, F(1, 3), 0, 1), (1, 0, 0, 1),
                   (0, 1, F(1, 2), F(1, 2)), (F(1, 2), 1, F(1, 3), F(2, 3))]
        for cases in itertools.product(configs, repeat=3):
            records = [(*row, F(1, i+2)) for i, row in enumerate(cases)]
            for winners in ([2, 4, 4], [5, 3, 2], [2, 2, 2]):
                p = min(winners, key=lambda j: (-winners.count(j), j))
                _, _, v = one(winners, p, sum(winners.count(i) == winners.count(p)
                                               for i in set(winners)), records)

                def optimum(slot):
                    menus = [[b, x, z]+([o] if h == slot else []) for h, (b, o, x, z, _) in zip(winners, records)]
                    best = max(sum(max(0, min(o, a)-b)*w for a, (b, o, x, z, w) in zip(out, records))
                               for out in itertools.product(*menus))
                    return v['G']-best
                self.assertEqual(v['R_star'], min(map(optimum, set(winners))))
                self.assertEqual(v['R_P'], optimum(p))


if __name__ == '__main__':
    unittest.main()
