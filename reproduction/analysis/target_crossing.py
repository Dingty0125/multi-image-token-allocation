"""Exact comparison of paired recovery on two matchings of the same four calls.

D joins a fixed description across displays. W joins two descriptions of
the same intended image at a fixed display. All regradings are shared across
the two matchings and the two definitions of a correction.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
import json

from paired_targets import check, completions, drop_count
from analysis.target_pairs import ROOT, LAYOUTS, panel, predicted, record, route_options


def pairing(x):
    """D minus W count of edges with both endpoints active."""
    a, b, c, d = x
    value = (a-d)*(c-b)
    check(value == a*c+b*d-a*b-c*d, "matching product")
    return value


def differences(rows):
    """Return D minus W for M_Q minus C_Q, repeated then joint errors."""
    b, o, _, _, s, w = zip(*rows, strict=True)
    result = []
    for arm in (s, w):
        h = [x*y for x, y in zip(o, arm)]
        bh = [x*y for x, y in zip(b, h)]
        result.append((pairing([x-y for x, y in zip(h, bh)]), pairing(h)-pairing(bh)))
    return tuple(a-b for a, b in zip(*result))


def possible_routes(rows, policy):
    if policy == "own":
        return [tuple(map(predicted, rows))]
    if policy == "display":
        return [p+q for p, q in product(route_options(*rows[:2], "either"),
                                         route_options(*rows[2:], "either"))]
    if policy == "photo":
        choices = {predicted(r)^r["display"] for r in rows}
        return [tuple(u^r["display"] for r in rows) for u in sorted(choices)]
    raise ValueError("unknown policy")


def candidate_sets(tag, policy, layout, root):
    rows = panel(tag, root)
    check(tag in ("familiar", "two"), "two cues required")
    groups, original, freed = [], [], []
    routing = Counter()
    for left in range(0, len(rows), 8):
        for shift in (0, 2):
            start = left+shift
            block = [rows[start^i] for i in (0, 3, 4, 7)]
            check(len({r["annotated"]^r["display"] for r in block}) == 1, "one physical target")
            check([r["display"] for r in block] == [0, 0, 1, 1], "display")
            check([r["iteration"]%2 for r in block] == [0, 1, 0, 1], "polarity")
            choices = possible_routes(block, policy)
            routing[str(len(choices))] += 1
            exact, options = set(), set()
            for slots in choices:
                v = [record(r, layout, s) for r, s in zip(block, slots, strict=True)]
                exact.add(differences([grades for grades, _ in v]))
                options.update(differences(x) for x in product(*map(completions, v)))
            check(bool(exact) and exact <= options, "feasible configuration")
            groups.append(block[0]["group"])
            original.append(tuple(sorted(exact)))
            freed.append(tuple(sorted(options)))
    return groups, original, freed, dict(routing)


def sharp_root(sets, minimum):
    """Use integer objectives at a rational trial point. All sums cross down."""
    t = F(1 if minimum else 0)
    choose = min if minimum else max
    while True:
        def objective(ab):
            a, b = ab
            return a*(t.denominator-t.numerator) + b*t.numerator
        support = [choose(v, key=objective) for v in sets]
        a, b = map(sum, zip(*support))
        check(a > 0 > b, "expected opposite strict endpoint signs")
        value = objective((a, b))
        if value == 0:
            check(t == F(a, a-b), "exact zero")
            # Group equal feasible sets. A common tie-break is sufficient.
            proof = Counter((v, ab) for v, ab in zip(sets, support, strict=True))
            return {"root": str(t), "endpoints": [a, b],
                    "witness": [dict(choices=[list(x) for x in v], take=list(ab), count=k)
                                for (v, ab), k in sorted(proof.items())]}
        new = F(a, a-b)
        check((new < t and value < 0) if minimum else (new > t and value > 0), "progress")
        t = new


def summarize(groups, options):
    check(len(groups) == len(options) > 0, "groups")
    bounds, drops = {}, {}
    for j, name in enumerate(("repeated", "joint")):
        totals = defaultdict(lambda: [0, 0])
        for g, v in zip(groups, options):
            totals[g][0] += min(t[j] for t in v)
            totals[g][1] += max(t[j] for t in v)
        bounds[name] = list(map(sum, zip(*totals.values())))
        drops[name] = drop_count(list(totals.values()))
    a, b = bounds["repeated"], bounds["joint"]
    direction = 1 if a[0] > 0 > b[1] else (-1 if a[1] < 0 < b[0] else 0)
    roots = None
    if direction:
        oriented = [tuple(sorted((direction*x, direction*y) for x, y in v)) for v in options]
        roots = [sharp_root(oriented, minimum) for minimum in (True, False)]
        check(F(roots[0]["root"]) <= F(roots[1]["root"]), "ordered bounds")
    return dict(bounds=bounds, delete=drops, orientation=direction, roots=roots)


def audit(tag, policy, root):
    results = []
    for layout in LAYOUTS:
        groups, raw, free, routing = candidate_sets(tag, policy, layout, root)
        results.append(dict(squares=len(groups), groups=len(set(groups)), choices=routing,
                            fixed=summarize(groups, raw), free=summarize(groups, free)))
    check(results[0] == results[1], "layouts")
    return results[0]


def analyze(root=ROOT):
    return {tag: {policy: audit(tag, policy, root) for policy in ("own", "display", "photo")}
            for tag in ("familiar", "two")}


if __name__ == "__main__":
    print(json.dumps(analyze(), sort_keys=True, indent=2))
