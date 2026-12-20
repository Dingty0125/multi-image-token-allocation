"""Independent integer check of the 20 ordinary-prefix resampling distributions.

Evaluate each shifted histogram polynomial in a radix larger than the
total number of resamples. Exponentiation and multiplication then store
the exact mass at each possible sum in successive digits without carries.
"""
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

SIZES = (157, 226, 174)


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key in resampling results")
    return result


def verify(term):
    assert term["denominator"] == 400
    histograms = term["histograms"]
    assert len(histograms) == 3
    total = math.prod(n**n for n in SIZES)
    size = (total.bit_length()+7)//8
    # Even after all convolutions, each digit is at most total.
    assert total < 1 << (8*size)
    start = degree = 0
    encoded = 1
    for entries, n in zip(histograms, SIZES, strict=True):
        assert entries and all(type(k) is type(c) is int and c > 0 for k, c in entries)
        assert len(dict(entries)) == len(entries) and entries == sorted(entries)
        assert sum(c for _, c in entries) == n
        left, right = entries[0][0], entries[-1][0]
        single = sum(c << (8*size*(k-left)) for k, c in entries)
        encoded *= single**n
        start += left*n
        degree += (right-left)*n
    raw = encoded.to_bytes((degree+1)*size, "little")
    values = [int.from_bytes(raw[j:j+size], "little") for j in range(0, len(raw), size)]
    assert values[0] > 0 and values[-1] > 0 and sum(values) == term["total"] == total
    net, low, high = term["net"]
    assert low <= net <= high
    assert sum(k*c for k, c in enumerate(values, start)) == net*total
    variance = Fraction(sum((k-net)**2*c for k, c in enumerate(values, start)), total)
    assert str(variance) == term["variance"]
    shells = Counter()
    for k, c in enumerate(values, start):
        shells[abs(k-net)] += c
    below = 0
    for r in sorted(shells):
        through = below+shells[r]
        if 400*through >= 399*total:
            assert 400*below < 399*total
            assert (r, below, through) == (term["radius"], term["below"], term["through"])
            assert term["sign"] == int(net-r > 0 and low > 0) - int(net+r < 0 and high < 0)
            return dict(net=net, radius=r, lower=start, upper=start+degree,
                        support=sum(bool(v) for v in values), bytes_per_coefficient=size)
        below = through
    raise AssertionError("missing radius")


def check(data):
    expected = {a+"."+b for a in ["D-O","U-O","Z-U","Z-D","interaction"] for b in ["all","E"]}
    expected.update("majority."+a for a in ["D","U","Z","101","X"])
    expected.update(a+".E" for a in ["Z-101","X-Z","X-101","D-101","D-U"])
    assert set(data["tests"]) == expected and len(expected) == 20
    return {k: verify(t) for k, t in data["tests"].items()}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="JSON printed by analysis.ordinary_suffix")
    content = json.loads(parser.parse_args().file.read_bytes(), object_pairs_hook=unique)
    print(json.dumps(check(content), indent=2, sort_keys=True))
