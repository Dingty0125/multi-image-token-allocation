"""Check the reconstruction of paired changes using tiny, exhaustive examples."""
import itertools
import unittest

import numpy as np

from analysis.equal_sources import summarize, STAGES


class SourceTest(unittest.TestCase):
    def test_paths_and_binary_flags(self):
        words = np.asarray(list(itertools.product((0, 1), repeat=4)))
        rows = words.T
        groups = np.arange(16)//2
        for flag in words:
            flags = np.tile(flag, (16, 1)).T
            d = summarize(rows, flags, rows, rows, groups)
            self.assertEqual(d['n'], 16)
            self.assertEqual(set(d['levels'].values()), {8})
            self.assertEqual({tuple(x) for x in d['path'].values()}, {(2, 0 if flag[:3].any() else 2)})
            for (i, j) in itertools.combinations(range(4), 2):
                r = d['changes'][STAGES[i]+STAGES[j]]
                self.assertEqual(r['left'], 4)
                self.assertEqual(r['right'], 4)
                self.assertEqual(r['clear_left'], 0 if flag[i] or flag[j] else 4)
                self.assertEqual(r['clear_right'], 0 if flag[i] or flag[j] else 4)
                possibilities = [
                    [a-b for a in ((0, 1) if flag[i] else (v[i],))
                     for b in ((0, 1) if flag[j] else (v[j],))]
                    for v in words]
                self.assertEqual((r['lo'], r['hi']),
                                 (sum(map(min, possibilities)), sum(map(max, possibilities))))

    def test_equal_scores_can_hide_two_directional_changes(self):
        g = [[1, 0], [0, 1], [1, 0], [1, 1]]
        flags = np.zeros((4, 2), dtype=int)
        d = summarize(g, flags, g, g, [3, 3])
        r = d['changes']['AD']
        self.assertEqual((r['net'], r['grade'], r['clear_pairs']), (0, 2, 1))
        self.assertEqual(d['changes']['AF']['grade'], 0)
        self.assertEqual(d['path']['010'], [1, 1])
        self.assertEqual(d['path']['101'], [1, 1])
        # An identical string within the same request must have one grade.
        with self.assertRaises(AssertionError):
            summarize(g, flags, g, flags, [3, 3])
        with self.assertRaises(AssertionError):
            summarize(g, flags, flags, g, [3, 3])

    def test_text_can_change_without_a_new_grade(self):
        g = [[1], [1], [1], [1]]
        flags = np.zeros((4, 1), dtype=int)
        d = summarize(g, flags, [[0], [1], [2], [3]], [[0], [0], [1], [2]], [2])
        self.assertEqual(d['changes']['AD']['tokens'], 1)
        self.assertEqual(d['changes']['AD']['text'], 0)
        self.assertEqual(d['changes']['DF']['text'], 1)
        self.assertEqual(d['changes']['DF']['grade'], 0)
        self.assertEqual(d['changes']['DU']['pairs'], 0)

    def test_four_bit_endpoints(self):
        # U, A, D, F in binary notation. The input layout is A, D, F, U.
        words = list(itertools.product((0, 1), repeat=4))
        def layout(seq):
            return np.array([v[1:]+v[:1] for v in seq]).T

        def sign(seq):
            return int(seq == (0, 1, 0, 0))-int(seq == (1, 0, 1, 1))

        for flag in words:
            for q in ((0, 1, 0, 0), (1, 0, 1, 1), (0, 0, 1, 0)):
                a = layout([q])
                d = summarize(a, layout([flag]), a, a, [5])
                ok = [v for v in words if all(f or x == y for f, x, y in zip(flag, q, v))]
                self.assertEqual(d['unique'], dict(net=sign(q), lo=min(map(sign, ok)), hi=max(map(sign, ok))))
                for v in words:
                    cell = d['UADF'][''.join(map(str, v))]
                    self.assertEqual(cell['n'], int(v == q))
                    self.assertEqual(cell['clear'], int(v == q and not any(flag)))
                    self.assertEqual(cell['possible'], int(v in ok))
