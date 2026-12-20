"""A two-layer attention example with identical visible visual sites.

All values are scalars. The only operation in each layer is a residual
addition of a causal attention average including self. All unmodified
logits are zero. This is an exact example, independent of the model runs.
"""
from fractions import Fraction as F


def tokens(n0, n1):
    """Physical (image, rank) keys, with four nonvisual markers."""
    return ('start1', *((0, j) for j in range(n0)), 'end1',
            'start2', *((1, j) for j in range(n1)), 'end2')


U = tokens(4, 4)
V = tokens(7, 1)
CORE = tokens(4, 1)
assert set(CORE) == set(U).intersection(V)


def bank(order):
    """Values entering the first and second layers at every physical position."""
    first = {k: F(int(k in ((1, 1), (1, 2), (1, 3)))) for k in order}
    second = {}
    for i, k in enumerate(order, start=1):
        second[k] = first[k] + sum(first[t] for t in order[:i])/i
    return first, second


def read(order, cache, totals):
    """The question sees existing nonvisual positions, the five shared sites and itself."""
    assert totals in ((4, 4), (7, 1)) and set(CORE) <= set(order)
    coefficients = {}
    for k in order:
        if k not in CORE:
            coefficients[k] = F()
        elif isinstance(k, str):
            coefficients[k] = F(1)
        else:
            coefficients[k] = F(totals[k[0]], (4, 1)[k[0]])
    assert sum(coefficients.values()) == 12
    state = F()
    path = []
    for layer in cache:
        # The query's own value enters with coefficient 1.
        numerator = state + sum(coefficients[k]*layer[k] for k in order)
        state += numerator/(sum(coefficients.values()) + 1)
        path.append(state)
    return tuple(path)


def mix(visual, markers):
    return tuple({k: b[k] if isinstance(k, str) else a[k] for k in CORE}
                 for a, b in zip(visual, markers, strict=True))


def run():
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    cache = {k: bank(order) for k, order in (('U', U), ('V', V), ('F', CORE))}
    for i in range(2):
        changes = [k for k in CORE if cache['U'][i][k] != cache['V'][i][k]]
        assert changes == (['end2'] if i else [])
    assert cache['U'][1]['end2'] == F(1, 4) and cache['V'][1]['end2'] == 0
    out = {}
    for sums in ((4, 4), (7, 1)):
        cases = {}
        for a, prefix in (('U', U), ('V', V)):
            cases['mask '+a] = read(prefix, cache[a], sums)
            for b in ('U', 'V'):
                states = read(CORE, mix(cache[a], cache[b]), sums)
                assert states == (0, F(1, 52) if b == 'U' else 0)
                cases[a+b] = states
            assert cases['mask '+a] == cases[a+a]
        cases['fresh'] = read(CORE, cache['F'], sums)
        assert cases['fresh'] == (0, 0)
        out[sums] = cases
    return out


if __name__ == '__main__':
    for w, values in run().items():
        print('Assigned totals', *w)
        for label, path in values.items():
            print(label, 'layer 1', path[0], 'layer 2', path[1], 'above threshold', path[1] > F(1, 104))
