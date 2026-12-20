"""Exact empirical resampling of whole photo pairs, after the matching analysis.

Uniform ordered draws of n of the n original groups. The scalar support can
include negative integers. No random seed, model calls or external packages.
This is a sensitivity diagnostic on an empirical distribution, not an added
confirmatory family. Grades are reused across the two matchings and all copies
of any group. For each scalar the extrema can be attained independently.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
import json

from paired_targets import check, completions, terms
from analysis.target_crossing import candidate_sets
from analysis.target_pairs import ROOT, PANELS, LAYOUTS, pairs

KINDS = ("repeated", "extra", "joint")
ARMS = ("P", "Q", "X")


@lru_cache(maxsize=256)
def distribution(hist):
    """Integer coefficients of P**n. P is shifted so its constant is positive."""
    check(bool(hist) and all(type(k) is int and type(v) is int and v > 0 for k, v in hist),
          "nonempty integer histogram")
    m = dict(hist)
    check(len(m) == len(hist), "distinct keys")
    n, low = sum(m.values()), min(m)
    offsets = [(x-low, v) for x, v in m.items() if x != low]
    # If D = P**n then P D' = n P' D. Equate the coefficients of z**(j-1).
    d = [m[low]**n]
    for j in range(1, (max(m)-low)*n+1):
        value = sum(((n+1)*k-j)*v*d[j-k] for k, v in offsets if k <= j)
        q, r = divmod(value, j*m[low])
        check(r == 0 and q >= 0, "integer coefficient")
        d.append(q)
    out = tuple((n*low+i, c) for i, c in enumerate(d) if c)
    total = n**n
    s = sum(x*v for x, v in m.items())
    check(sum(v for _, v in out) == total, "mass")
    check(sum(v*x for x, v in out) == s*total, "mean")
    check(n*sum((x-s)**2*v for x, v in out) ==
          (n*sum(v*x*x for x, v in m.items())-s*s)*total, "variance")
    return out


def summary(triples):
    """Count every ordered resample. Each group gives measured, minimum, maximum."""
    check(triples and all(l <= x <= u for x, l, u in triples), "group endpoints")
    n = len(triples)
    total = n**n
    saved = {}
    for label, col in zip(("recorded", "lower", "upper"), zip(*triples), strict=True):
        hist = tuple(sorted(Counter(col).items()))
        counts = distribution(hist)
        s = sum(col)
        tails = [sum(v for x, v in counts if sign*x > 0) for sign in (-1, 1)]
        item = dict(hist=[list(r) for r in hist], observed=s, negative=tails[0], positive=tails[1])
        if label == "recorded":
            distance = Counter()
            for x, v in counts:
                distance[abs(x-s)] += v
            mass = 0
            for radius, v in sorted(distance.items()):
                if (mass+v)*20 >= 19*total:
                    item.update(radius=radius, below=mass, through=mass+v)
                    break
                mass += v
            check(item["below"]*20 < 19*total <= item["through"]*20, "minimal radius")
        saved[label] = item
    check(saved["upper"]["negative"] <= saved["recorded"]["negative"] <= saved["lower"]["negative"]
          and saved["lower"]["positive"] <= saved["recorded"]["positive"] <= saved["upper"]["positive"],
          "stochastic order")
    return saved


def paired(tag, order, layout, root):
    n = PANELS[tag][3]
    values = {(kind, arm): [[0, 0, 0] for _ in range(n)] for kind in KINDS for arm in ARMS}
    for g, matches in pairs(tag, order, layout, "own", root):
        [(first, second)] = matches
        fixed = terms(first[0], second[0])
        options = [terms(x, y) for x, y in product(completions(first), completions(second))]
        for (kind, arm), groups in values.items():
            possible = [d[kind][arm] for d in options]
            groups[g][0] += fixed[kind][arm]
            groups[g][1] += min(possible)
            groups[g][2] += max(possible)
    return values


def linked(tag, layout, root):
    n = PANELS[tag][3]
    groups, original, free, _ = candidate_sets(tag, "own", layout, root)
    result = {}
    for label, direction in zip(KINDS, ((1, 0), (-1, 1), (0, 1)), strict=True):
        a, b = direction
        values = [[0, 0, 0] for _ in range(n)]
        for g, fixed, feasible in zip(groups, original, free, strict=True):
            [(x, y)] = fixed
            # Subtract within each assignment before optimizing the extra component.
            allowed = [a*u+b*v for u, v in feasible]
            values[g][0] += a*x+b*y
            values[g][1] += min(allowed)
            values[g][2] += max(allowed)
        result[label, "Q"] = values
    return result


def simultaneous(result):
    """Bonferroni lower bound and weakest marginal upper bound on strict reversals.

    For fixed resampling multiplicities, failure for any permitted grading
    in any comparison is a union. Its complement requires every comparison
    to succeed under every permitted grading. No independence is necessary.
    """
    from fractions import Fraction

    def bound(kinds):
        events = []
        for panel in result.values():
            for key in ("word", "order"):
                if key not in panel:
                    continue
                for k in kinds:
                    p = panel[key][k+".P"]["upper"]["negative"]
                    q = panel[key][k+".Q"]["lower"]["positive"]
                    events.extend(Fraction(v, panel["total"]) for v in (p, q))
        check(len(events) == 10*len(kinds), "ten directions per rule")
        fail = sum(1-prob for prob in events)
        return dict(terms=len(events), lower=str(max(Fraction(0), 1-fail)), upper=str(min(events)))

    return {k: bound(ks) for k, ks in (("repeated", ("repeated",)), ("extra", ("extra",)),
                                       ("joint", ("joint",)), ("extra_and_joint", ("extra", "joint")))}


def analyze(root=ROOT):
    result = {}
    rows = 0
    for tag, (_, _, _, n, width) in PANELS.items():
        out = dict(pairs=n, total=n**n)
        for name in (("word", "order", "linked") if width == 4 else ("order",)):
            a, b = [linked(tag, layout, root) if name == "linked" else paired(tag, name == "order", layout, root)
                    for layout in LAYOUTS]
            check(a == b, "same scores and marks at group level")
            out[name] = {f"{k}.{p}": summary(x) for (k, p), x in a.items()}
            rows += len(a)
        result[tag] = out
    check(rows == 51, "all scalar comparisons")
    return dict(panels=result, simultaneous=simultaneous(result))


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, sort_keys=True))
