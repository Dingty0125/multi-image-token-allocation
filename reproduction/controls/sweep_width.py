"""Choice of additional ordinary probes after the original four widths."""
from argparse import ArgumentParser
from math import gcd
import json

from .four_widths import size


def predicts(h, s, positive=False):
    """Whether one full extra sweep fixes all four scalar contrasts."""
    n = size(h)
    if type(s) is not int or not 1 <= s <= 2*n:
        raise ValueError('invalid total')
    period = n//4
    if positive and s <= period:
        return False
    t = min(s, 2*n-s)
    step = gcd(t, period) if t >= period else period-t
    return h % step == 0


def sweep(h, s, positive=False):
    """List all actual pairs with the indicated extra total."""
    n = size(h)
    if type(s) is not int or not 1 <= s <= 2*n:
        raise ValueError('invalid total')
    a = int(positive)
    return [(i,s-i) for i in range(max(a,s-n), min(n,s-a)+1)]


def designs(h):
    """Pairs, allowing empty extra sources in the first two designs."""
    size(h)
    return {
        'single_source': [(0,j*h) for j in range(1,5)],
        'common_with_endpoints': [(j*h,(7-j)*h) for j in range(4,8)],
        'positive_common': [(j*h,(9-j)*h) for j in range(5,9)],
        'positive_four': [(8*h,h),(4*h,h),(4*h,2*h),(5*h,h)],
        'positive_five': [(1,8*h)]+[(1,j*h) for j in range(1,5)]
    }


def anchored(h, pairs):
    """Use the original bipartite prefix graph, without assuming the residue formula."""
    from .four_widths import baseline
    n = size(h)
    right = n+1
    parent = list(range(2*right))
    def root(x):
        while parent[x]!=x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    parent[right] = 0
    for i,k in list(baseline(h))+list(pairs):
        if not (type(i) is type(k) is int and 0<=i<=n and 0<=k<=n and i+k>0):
            raise ValueError('invalid split')
        a,b = root(i),root(right+k)
        if a!=b:
            parent[b] = a
    # At each of the eight crossed configurations, inspect both cumulative sums.
    return all(root(i)==root(0)==root(right+8*j*h-i)
               for j in range(1,5) for i in (j*4*h,j*7*h))


def checks(h):
    n = size(h)
    report = dict(h=h,N=n)
    for positive in (False,True):
        hits = []
        for s in range(1,2*n+1):
            resolves = anchored(h,sweep(h,s,positive))
            assert resolves==predicts(h,s,positive), (h,s,positive)
            if resolves:
                hits.append(s)
        assert min(hits)==(8*h+1 if positive else 7*h)
        report['two_sources' if positive else 'with_endpoints'] = dict(
            widths_tested=2*n, smallest=min(hits), sufficient=len(hits),
            insufficient=[s for s in range(1,2*n+1) if s not in hits])
    report['designs'] = {}
    for name,pairs in designs(h).items():
        assert anchored(h,pairs),name
        if name.startswith('positive'):
            assert all(min(p)>0 for p in pairs)
        assert all(not anchored(h,pairs[:j]+pairs[j+1:]) for j in range(len(pairs)))
        report['designs'][name] = dict(pairs=pairs,positions=sum(i+k for i,k in pairs))
    return report


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions to verify the construction')
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--step', type=int, default=12)
    print(json.dumps(checks(parser.parse_args().step),indent=2))

