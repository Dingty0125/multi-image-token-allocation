"""Check both mixed prefixes and the influence of individual positions and self."""
from fractions import Fraction as F
import unittest
from controls import history_example as model


def crossed_query(visual, markers, weights):
    """Compute each visible state directly from its unreduced physical prefix."""
    def state(prefix, position, layer):
        occupied = sorted(set(prefix) | {0, 1, 2, 3, 4, 8, 9, 10, 14})
        visible = [j for j in occupied if j <= position]
        start = lambda j: int(11 <= j <= 13)
        return F(start(position)) + layer*F(sum(map(start, visible)), len(visible))
    result = []
    q = F(0)
    for layer in (0, 1):
        image1 = sum(state(visual, i, layer) for i in (1, 2, 3, 4))
        image2 = state(visual, 10, layer)
        nonvisual = sum(state(markers, i, layer) for i in (0, 8, 9, 14))
        q += (F(weights[0], 4)*image1 + weights[1]*image2 + nonvisual + q)/13
        result.append(q)
    return tuple(result)


class CacheCross(unittest.TestCase):
    def test_crosses(self):
        extra = {'U': (11, 12, 13), 'V': (5, 6, 7)}
        for weights, outputs in model.run().items():
            for a in extra:
                for b in extra:
                    self.assertEqual(crossed_query(extra[a], extra[b], weights), outputs[a+b])

    def test_sources_and_self(self):
        for w in ((4, 4), (7, 1)):
            for order in (model.U, model.V):
                for source in order:
                    zero = {k: F() for k in order}
                    final = zero.copy()
                    final[source] = F(13)
                    if source not in model.CORE:
                        expected = 0
                    elif isinstance(source, str):
                        expected = 1
                    else:
                        expected = F(w[0], 4) if source[0] == 0 else F(w[1])
                    self.assertEqual(model.read(order, (zero, final), w), (0, expected))
                first = dict(zero, start1=F(13))
                self.assertEqual(model.read(order, (first, zero), w), (1, F(14, 13)))
        for layer in (0, 1):
            a = {key: (1, layer, i) for i, key in enumerate(model.U)}
            b = {key: (2, layer, i) for i, key in enumerate(model.V)}
            result = model.mix([a], [b])[0]
            for key, source in result.items():
                self.assertEqual(source, (b if isinstance(key, str) else a)[key])


if __name__ == '__main__':
    unittest.main()
