"""Independent direct attention on a tiny residual model."""
from fractions import Fraction as F
import unittest

from controls import history_example as model


def full_sequence(kept, weights, restrict=True):
    """Run all prefix and question positions at once. Indices are for the uncompressed layout."""
    # Four zero-valued shared visual sites on image one, then its three extras.
    # The common site on image two precedes its three unit-valued extras.
    prefix = [0, 1, 2, 3, 4] + list(kept[0]) + [8, 9, 10] + list(kept[1]) + [14]
    sequence = prefix + [15]
    values = {i: F(i in (11, 12, 13)) for i in sequence}
    states = []
    for _ in range(2):
        layer = {}
        for i in sequence:
            num, den = F(), F()
            for j in sequence:
                if j > i:
                    continue
                coeff = F(1)
                if i == 15:
                    if j in (5, 6, 7, 11, 12, 13):
                        coeff = F(not restrict)
                    elif j in (1, 2, 3, 4):
                        coeff = F(weights[0], 4)
                    elif j == 10:
                        coeff = F(weights[1])
                num += coeff * values[j]
                den += coeff
            layer[i] = values[i] + num / den
        values = layer
        states.append(layer[15])
    return tuple(states)


class CacheExample(unittest.TestCase):
    def test_residual(self):
        outputs = model.run()
        for weights, trial in outputs.items():
            for label, extra in [('mask U', ((), (11, 12, 13))),
                                 ('mask V', ((5, 6, 7), ())),
                                 ('fresh', ((), ()))]:
                self.assertEqual(full_sequence(extra, weights), trial[label])
            self.assertEqual(trial['UU'], trial['VU'])
            self.assertEqual(trial['VV'], trial['UV'])
            self.assertGreater(trial['UU'][1], F(1, 104))
            self.assertLess(trial['VV'][1], F(1, 104))

    def test_exposing_extras_breaks_alignment(self):
        extra = ((), (11, 12, 13))
        for weights in [(4, 4), (7, 1)]:
            masked = full_sequence(extra, weights)
            direct = full_sequence(extra, weights, restrict=False)
            self.assertEqual(masked[0], 0)
            self.assertGreater(direct[0], 0)
            self.assertNotEqual(masked[1], direct[1])


if __name__ == '__main__':
    unittest.main()
