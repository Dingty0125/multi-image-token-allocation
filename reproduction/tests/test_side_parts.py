"""Unequal group sizes, one empty subset, opposite orientations and both uncertainty flags."""
import unittest
from analysis import side_parts


def example(group, predicted, annotated, before, after, flagged=()):
    scores = [0.]*16
    out = dict(group=group, slot=predicted, annotated=annotated, score=scores, old=[0.]*8,
               different=[0]*8, tie=[0]*16, cap=[0]*16)
    j = 2*predicted
    scores[4+j] = before
    scores[12+j] = after
    for kind, level in flagged:
        out[kind][4*level+j] = 1
    return out


class Parts(unittest.TestCase):
    def test_component(self):
        # Four records. One matching question has half the total weight.
        rows = [example(0, 1, 1, 0, 1), example(1, 0, 1, 1, 0),
                example(1, 1, 0, 1, 0), example(1, 1, 1, .75, .5)]
        raw, info = side_parts.split(dict(groups=2, examples=rows), 'score')
        self.assertEqual(info['records'], dict(all=4, hit=2, miss=2))
        self.assertAlmostEqual(info['weight']['hit'], 2/3)
        self.assertAlmostEqual(info['weight']['miss'], 1/3)
        self.assertEqual(raw['even.other_high.hit'], [1., -.25/3])
        self.assertEqual(raw['even.other_high.miss'], [0., -2/3])
        self.assertEqual(raw['even.other_high.all'], [1., -.75])
        self.assertEqual(raw['even.other_mean.all'], [.5, -.375])
        self.assertEqual(raw['change.other.all'], [-.5, .375])
        for x in info['flag_bounds']['even.other_high.all']:
            self.assertAlmostEqual(x, .125)

    def test_flags(self):
        for d in (0, 1):
            for flags, expected in [
                ([], [.25, .25]),
                ([('cap', 3)], [-.5, .5]),
                ([('tie', 1)], [-.25, .75]),
                ([('cap', 1), ('tie', 3)], [-1., 1.]),
                ([('tie', 2), ('cap', 0)], [.25, .25])]:
                row = example(0, d, 1-d, .5, .75, flags)
                raw, info = side_parts.split(dict(groups=1, examples=[row]), 'score')
                self.assertEqual(info['records']['hit'], 0)
                self.assertEqual(info['flag_bounds']['even.other_high.hit'], [0., 0.])
                self.assertEqual(info['flag_bounds']['even.other_high.miss'], expected)
                self.assertEqual(raw['even.other_high.hit'], [0.])
                self.assertEqual(raw['even.other_high.miss'], [.25])
                self.assertEqual(raw['target.other_high.all'], [0.])


if __name__ == '__main__':
    unittest.main()
