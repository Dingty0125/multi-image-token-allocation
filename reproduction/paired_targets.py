"""Compare two meanings of an error on a target with multiple descriptions.

For each version the binary coordinates are B, O, M_P, C_P, M_Q, C_Q.
Only the six recorded grades enter the arithmetic. A marked grade can be
freed to either value. This module knows nothing about the correct image.
"""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

ARM = ("B", "O", "MP", "CP", "MQ", "CQ")
HEADER = ("group", "target", "version", *ARM)
COMP = ("P", "Q", "X", "D")
JOINT = ("repeated", "extra", "joint")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def score(y):
    """One binary six-grade record. Eligibility is computed separately."""
    b, o, v, k, s, w = y
    return dict(G=1, MP=v, CP=k, MQ=s, CQ=w,
                P=v-k, Q=s-w, X=s-k, D=(s-w)-(v-k))


def gain(y):
    return y[0] == 0 and y[1] == 1


def row_names():
    for name in ("A", "B", "pooled"):
        for test in ("all", "shared", "only", "other00", "other10", "other11",
                     "other_right", "other_wrong"):
            yield name + "_" + test
    yield from JOINT


NAMES = tuple(row_names())
ZERO = {key: 0 for key in score((0,)*6)}


def terms(x, y):
    """Return additive contributions. No division by an uncertain gain count."""
    out = {k: ZERO for k in NAMES}
    for name, a, other in (("A", x, y), ("B", y, x)):
        if not gain(a):
            continue
        tests = ["all", "other_right" if other[0] else "other_wrong"]
        if gain(other):
            tests.append("shared")
        else:
            tests += ["only", f"other{other[0]}{other[1]}"]
        vec = score(a)
        for test in tests:
            out[name+"_"+test] = vec
            key = "pooled_"+test
            out[key] = {s: out[key][s]+v for s, v in vec.items()}
    # The controls need two correct responses under both definitions.
    z = tuple(a*b for a, b in zip(x, y, strict=True))
    if gain(z):
        out["joint"] = score(z)
        out["repeated" if gain(x) and gain(y) else "extra"] = out["joint"]
    return out


def scalar(t):
    """Statistics optimized under one common assignment within each target."""
    r = {k+"."+s: t[k][s] for k in NAMES for s in ("G", *COMP)}
    for s in COMP:
        r["other_right_less_wrong."+s] = t["pooled_other_right"][s]-t["pooled_other_wrong"][s]
        for k in ("all", "shared", "only"):
            r["B_less_A_"+k+"."+s] = t["B_"+k][s]-t["A_"+k][s]
    return r


def completions(record):
    grade, free = record
    check(len(grade) == len(free) == 6, "six grades and markers required")
    choices = []
    for y, f in zip(grade, free, strict=True):
        check(y in (0, 1) and f in (0, 1), "expected binary grades and markers")
        choices.append((0, 1) if f else (int(y),))
    return product(*choices)


def drop_count(groups):
    """Least whole-group deletions to break a forced strict sign.

    Each entry is (low, high). Match choices are independent between and
    within groups. None means that a nonempty residual cannot break the sign.
    """
    check(groups and all(a <= b for a, b in groups), "bad intervals")
    total = sum(a for a, b in groups)
    if total > 0:
        values = [a for a, b in groups]
    elif sum(b for a, b in groups) < 0:
        values = [-b for a, b in groups]
        total = sum(values)
    else:
        return 0
    for i, v in enumerate(sorted(values, reverse=True), 1):
        total -= v
        if total <= 0:
            return i if i < len(values) else None
    raise ArithmeticError("deletion sum")


def line(lo, hi):
    """Report both endpoints and any unique root in the unit interval."""
    root = None if lo == hi else Fraction(-lo, hi-lo)
    return dict(zero=int(lo), one=int(hi),
                root=str(root) if root is not None and 0 <= root <= 1 else None)


def check_extremes(options):
    # Per-contrast equality proves simultaneous endpoint attainment here.
    # No joint guarantee across different contrasts is needed.
    for metric in ("P", "Q", "X"):
        pts = {(x["repeated."+metric], x["joint."+metric]) for x in options}
        check(pts <= {(-1, -1), (0, -1), (0, 0), (0, 1), (1, 1)}, "nonbinary trajectory")
        for pick in (min, max):
            check(tuple(pick(p) for p in zip(*pts)) in pts, "unattainable line")


def endpoints(by_group):
    groups = list(by_group.values())
    keys = groups[0][0].keys()
    bounds, drop = {}, {}
    for name in keys:
        ranges = [(lo[name], hi[name]) for lo, hi in groups]
        bounds[name] = [sum(v) for v in zip(*ranges)]
        drop[name] = drop_count(ranges)
    curves = {}
    for s in ("P", "Q", "X"):
        curves[s] = [line(*ab) for ab in zip(bounds["repeated."+s], bounds["joint."+s])]
    return dict(bounds=bounds, drops=drop, curves=curves)


def analyze(matches):
    """Match items are (group, candidates).

    Use one candidate to measure an actual policy. Use several admissible
    alternatives per match to envelope a common-route sensitivity test.
    A candidate contains the two (grade, free) records. All matches must
    represent disjoint sets of physical calls.
    """
    keys = tuple(scalar(terms((0,)*6, (0,)*6)))
    by_group = defaultdict(lambda: (Counter(), Counter()))
    fixed = defaultdict(lambda: (Counter(), Counter()))
    totals = {name: Counter() for name in NAMES}
    active = defaultdict(set)
    anchors = Counter()
    point_policy = True
    n = 0
    for group, candidates in matches:
        check(candidates, "empty local choices")
        n += 1
        point_policy &= len(candidates) == 1
        choices, original = [], []
        for x, y in candidates:
            a, b = list(completions(x)), list(completions(y))
            original.append(scalar(terms(x[0], y[0])))
            choices.extend(scalar(terms(j, k)) for j, k in product(a, b))
        check_extremes(choices)
        for agg, items in ((by_group, choices), (fixed, original)):
            lo, hi = agg[group]
            for key in keys:
                vs = [r[key] for r in items]
                lo[key] += min(vs)
                hi[key] += max(vs)
        if len(candidates) == 1:
            x, y = candidates[0]
            a, b = x[0], y[0]
            anchors["".join(map(str, (*a[:2], *b[:2])))] += 1
            for k, v in terms(a, b).items():
                totals[k].update(v)
                if v["G"]:
                    active[k].add(group)
    check(n > 0, "empty comparison")
    out = dict(matches=n, groups=len(by_group), fixed=endpoints(fixed), free=endpoints(by_group))
    for k, (l, h) in out["fixed"]["bounds"].items():
        a, b = out["free"]["bounds"][k]
        check(a <= l <= h <= b, "observed outside flagged range")
    if point_policy:
        result = {k: dict(totals[k], groups=len(active[k])) for k in NAMES}
        out.update(rows=result, anchors=dict(anchors))
        for k, v in scalar(result).items():
            check(out["fixed"]["bounds"][k] == [v, v], k)
        for m in ZERO:
            check(result["joint"][m] == result["repeated"][m]+result["extra"][m], m)
            check(result["pooled_all"][m] ==
                  result["pooled_other_right"][m]+result["pooled_other_wrong"][m], m)
        check(result["pooled_shared"]["G"] == 2*result["repeated"]["G"], "shared")
        check(result["pooled_other11"]["G"] == result["extra"]["G"], "extra")
    return out


def read_csv(path):
    """One A and one B row per target. A star frees the stored grade."""
    groups = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src, strict=True)
        check(tuple(next(reader, ())) == HEADER, "wrong header")
        for i, row in enumerate(reader, 2):
            check(len(row) == len(HEADER), f"width on row {i}")
            group, target, tag, *values = row
            check(group and target and group.strip() == group and target.strip() == target, "IDs")
            check(tag in ("A", "B"), "expected version A or B")
            pair = groups[group, target]
            check(tag not in pair, "duplicate version")
            check(set(values) <= {"0", "1", "0*", "1*"}, "binary grades with optional *")
            pair[tag] = (tuple(int(v[0]) for v in values), tuple(int(v.endswith("*")) for v in values))
    for (group, target), pair in groups.items():
        check(set(pair) == {"A", "B"}, f"missing version in group {group}")
        yield group, [(pair["A"], pair["B"])]

def show(report):
    print("G = gains, P/Q = M minus C with matched starts, X = suffix minus counts")
    print("Q and X ranges free flagged calls and recompute eligibility.")
    print("Comparison     Groups     G     P     Q     X      Q range      X range")
    for name in JOINT:
        v = report["rows"][name]
        def cell(metric):
            lo, hi = report["free"]["bounds"][name+"."+metric]
            return f"[{lo},{hi}]"
        print(f"{name:<14}{v['groups']:>7}{v['G']:>6}{v['P']:>6}{v['Q']:>6}{v['X']:>6}"
              f"{cell('Q'):>13}{cell('X'):>13}")
    for title, block in (("Observed", "fixed"), ("With flags", "free")):
        a, b = report[block]["curves"]["Q"]
        print(f"{title} Q bounds from repeated to joint")
        for label, item in (("lower", a), ("upper", b)):
            print(f"  {label} {item['zero']} to {item['one']}, zero at {item['root'] or 'no unique crossing'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--csv", type=Path)
    group.add_argument("--panel", choices=("familiar", "single", "two"))
    parser.add_argument("--order", action="store_true", help="match the two display orders")
    parser.add_argument("--exchange", action="store_true", help="use the second batch layout")
    parser.add_argument("--export", action="store_true", help="write the measured CSV to stdout")
    parser.add_argument("--json", action="store_true", help="report all fixed-policy fields")
    args = parser.parse_args()
    if args.csv:
        if args.order or args.exchange or args.export:
            parser.error("the CSV supplies both versions and all grades")
        try:
            report = analyze(read_csv(args.csv))
        except (ValueError, csv.Error, OSError) as problem:
            parser.error(str(problem))
    else:
        from analysis.target_pairs import pairs, export
        if args.panel == "single" and not args.order:
            parser.error("Single supports --order only")
        if args.export and args.json:
            parser.error("select CSV export or JSON results")
        matched = list(pairs(args.panel or "two", order=args.order,
                             layout="exchange" if args.exchange else "primary"))
        if args.export:
            export(matched)
            return
        report = analyze(matched)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        show(report)


if __name__ == "__main__":
    main()
