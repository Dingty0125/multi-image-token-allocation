"""Paired comparisons on the photo panels, including eligibility after regrading."""
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from math import prod
from . import matched_s as design
from .photo_pool import law

B, M, K, D, R, X, O, Z = range(8)
TAGS = design.TAGS
SIZES = design.base.prior.SIZES
MASKS = ("all", "gain", "both_wrong", "correct", "errors")
assert (B, O) == (design.B, design.O)


@lru_cache(maxsize=32768)
def interval(y, flags, first, second):
    """Evaluate one response per distinct involved policy, shared wherever it occurs."""
    assert len(y) == len(flags) == 8 and set(y + flags) <= {0, 1}
    selected = sorted({B, O, first, second})
    values, marks = (tuple(r[i] for i in selected) for r in (y, flags))
    bounds = {name: [1, -1] for name in MASKS}
    for assignment in design.choices(values, marks):
        grades = dict(zip(selected, assignment, strict=True))
        b, o = grades[B], grades[O]
        d = grades[first] - grades[second]
        for name, weight in zip(MASKS, (1, (1-b)*o, (1-b)*(1-o), b, 1-b), strict=True):
            lo, hi = bounds[name]
            bounds[name] = [min(lo, d*weight), max(hi, d*weight)]
    return bounds


def panel(rows, arms, contrasts):
    """Count grades and all discordances. A gain always uses this run's B and O."""
    n, flags = Counter({m: 0 for m in MASKS}), Counter({a: 0 for a in arms})
    hits = {a: Counter({m: 0 for m in MASKS}) for a in arms}
    counts = {name: {m: Counter(win=0, loss=0, low=0, high=0) for m in MASKS}
              for name in contrasts}
    pairs = set()
    errors = marked = 0
    for r in rows:
        pairs.add((r.tag, r.pair))
        ok = design.include(r.y)
        n.update(ok)
        marked += int(any(r.flags))
        errors += r.error
        for i, arm in enumerate(arms):
            hits[arm].update({m: v*r.y[i] for m, v in ok.items()})
            flags[arm] += r.flags[i]
        for name, (a, b) in contrasts.items():
            d = r.y[a] - r.y[b]
            bounds = interval(r.y, r.flags, a, b)
            for m, take in ok.items():
                lo, hi = bounds[m]
                assert lo <= d*take <= hi
                c = counts[name][m]
                c["win"] += (d == 1) * take
                c["loss"] += (d == -1) * take
                c["low"] += lo
                c["high"] += hi
    assert n["all"] == len(rows) == n["correct"]+n["errors"]
    assert n["errors"] == n["gain"]+n["both_wrong"]
    for arm, t in hits.items():
        t["lost"] = n["correct"] - t["correct"]
        assert t["all"] == n["correct"]-t["lost"]+t["gain"]+t["both_wrong"]
    for term, (a, b) in contrasts.items():
        for m, c in counts[term].items():
            c["net"] = c["win"] - c["loss"]
            assert c["net"] == hits[arms[a]][m] - hits[arms[b]][m]
            assert c["low"] <= c["net"] <= c["high"]
            assert c["win"]+c["loss"] <= n[m]
            if m == "gain" and b == O:
                assert c["win"] == 0 and c["high"] <= 0
    return dict(n=dict(n), pairs=len(pairs), preview_errors=errors, marked=marked, flags=dict(flags),
                hits={arm: dict(t) for arm, t in hits.items()},
                contrasts={k: {m: dict(x) for m, x in v.items()} for k, v in counts.items()})


def summarize(rows, arms, contrasts):
    result = {t: panel([r for r in rows if r.tag == t], arms, contrasts) for t in TAGS}
    for key, tags in (("pool", TAGS), ("evaluation", TAGS[1:])):
        result[key] = v = panel([r for r in rows if r.tag in tags], arms, contrasts)
        for m in MASKS:
            assert v["n"][m] == sum(result[t]["n"][m] for t in tags)
            for term, block in v["contrasts"].items():
                for k, x in block[m].items():
                    assert x == sum(result[t]["contrasts"][term][m][k] for t in tags)
    return result


def mass_band(histograms, grade, denominator):
    """Minimum symmetric integer radius with mass at least (d-1)/d."""
    assert denominator > 1 and all(min(h.values()) > 0 for h in histograms)
    net, low, high = [grade[k] for k in ("net", "low", "high")]
    assert low <= net <= high
    mass = law(histograms)
    total = sum(mass.values())
    assert total == prod(sum(h.values())**sum(h.values()) for h in histograms)
    assert sum(x*c for x, c in mass.items()) == net*total
    variance = sum(sum(x*x*k for x, k in h.items()) -
                   Fraction(sum(x*k for x, k in h.items())**2, sum(h.values())) for h in histograms)
    assert sum((x-net)**2*c for x, c in mass.items()) == total*variance
    shells = Counter()
    for x, c in mass.items():
        shells[abs(x-net)] += c
    below = 0
    for radius in sorted(shells):
        through = below+shells[radius]
        if through*denominator >= total*(denominator-1):
            break
        below = through
    assert denominator*below < total*(denominator-1) <= denominator*through
    sign = int(net > radius and low > 0) - int(net < -radius and high < 0)
    return dict(histograms=[sorted([v, c] for v, c in h.items()) for h in histograms],
                net=[net, low, high], radius=radius, below=below, through=through,
                total=total, variance=str(variance), sign=sign, denominator=denominator)


def family(rows, evaluation, contrasts, tests):
    """Include pairs with no eligible requests as zeros in the original panel."""
    result = {}
    for term, m in tests:
        a, b = contrasts[term]
        totals = {tag: [0]*SIZES[tag][0] for tag in TAGS[1:]}
        for r in rows:
            if r.tag in totals:
                assert 0 <= r.pair < len(totals[r.tag])
                totals[r.tag][r.pair] += design.include(r.y)[m]*(r.y[a]-r.y[b])
        hist = [Counter(totals[tag]) for tag in TAGS[1:]]
        assert [sum(h.values()) for h in hist] == [157, 226, 174]
        grade = evaluation["contrasts"][term][m]
        result[term+"."+m] = mass_band(hist, grade, 20*len(tests))
    assert len(result) == len(tests)
    return result
