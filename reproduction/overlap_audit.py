"""How much of the change can involve the same gains? Two complete widths, no dependencies."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal, InvalidOperation
from fractions import Fraction as F
import json
import math
from pathlib import Path
import sys


ARMS = ("B", "M", "C", "O")
MODES = ("none", "bo", "full")
KEYS = {"none": (), "bo": ("bo_request",), "full": ("request",)}
MEANING = {
    "Q": "panel gain masses and signed totals only, outer bounds",
    "A": "gain masses and signed totals by group, outer bounds",
    "U": "unordered four-grade records by group, sharp limits",
    "P": "U plus links for B and O only, sharp limits",
    "L": "observed links for all grades"
}


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def grade(x):
    """Use the decimal representation supplied, including decimals exported from floats."""
    if isinstance(x, F):
        v = x
    else:
        try:
            d = Decimal(str(x))
        except (InvalidOperation, ValueError) as e:
            raise ValueError("invalid numeric grade") from e
        require(d.is_finite() and 0 <= d <= 1, "finite grades in [0,1] required")
        v = F(d)
    require(0 <= v <= 1, "grade outside [0,1]")
    return v


def csv_rows(file):
    reader = csv.DictReader(file, strict=True)
    names = sorted(reader.fieldnames or ())
    for mode, keys in KEYS.items():
        if names == sorted(("group", "width") + ARMS + keys):
            break
    else:
        raise ValueError("expected group,width,B,M,C,O and optionally request or bo_request")

    def rows():
        for row in reader:
            require(None not in row and None not in row.values(), f"malformed row {reader.line_num}")
            yield (row["group"], row[keys[0]] if keys else None, row["width"],
                   *(row[k] for k in ARMS))
    return rows(), mode


def validate(rows, mode):
    require(mode in MODES, "unknown linkage")
    data = defaultdict(lambda: defaultdict(list))
    seen = {}
    for row in rows:
        require(len(row) == 7, "expected group,key,width,B,M,C,O")
        g, key, w, *x = row
        require(isinstance(g, str) and g.strip() == g and g, "invalid group")
        require(str(w).isascii() and str(w).isdigit() and int(w) > 0, "invalid width")
        w = int(w)
        if mode != "none":
            require(isinstance(key, str) and key.strip() == key and key, "invalid request")
            ids = seen.setdefault(w, set())
            require((g,key) not in ids, "duplicate key in group and width")
            ids.add((g,key))
        else:
            require(key is None, "remove request keys for unlinked rows")
        data[w][g].append((key, tuple(map(grade,x))))
        require(len(data) <= 2, "expected only two widths")
    require(len(data) == 2, "two complete widths required")
    lo, hi = sorted(data)
    require(data[lo].keys() == data[hi].keys(), "unmatched groups")
    if mode != "none":
        require(seen[lo] == seen[hi], "different request keys within group")
    pairs = []
    for g in sorted(data[lo]):
        a, b = [[x for _, x in sorted(data[w][g])] for w in (lo,hi)]
        require(len(a) == len(b), "unequal group sizes between widths")
        pairs.append((a,b))
    return [lo,hi], pairs


def minimum(c):
    """Square integral assignment. Check the feasibility and value of both certificates."""
    n = len(c)
    require(all(len(row) == n for row in c), "non-square costs")
    # p[j] is the matched row in column j. 0 is the temporary root.
    u = [0]*(n+1)
    v = [0]*(n+1)
    p = [0]*(n+1)
    for row in range(1,n+1):
        p[0] = row
        j = 0
        used = {0}
        via = [0]*(n+1)
        slack = [None]*(n+1)
        while True:
            i = p[j]
            delta = None
            for h in range(1,n+1):
                if h in used:
                    continue
                reduced = c[i-1][h-1] - u[i] - v[h]
                if slack[h] is None or reduced < slack[h]:
                    slack[h] = reduced
                    via[h] = j
                if delta is None or slack[h] < delta:
                    delta, best = slack[h], h
            for h in range(n+1):
                if h in used:
                    u[p[h]] += delta
                    v[h] -= delta
                else:
                    slack[h] -= delta
            j = best
            if not p[j]:
                break
            used.add(j)
        while j:
            p[j] = p[via[j]]
            j = via[j]
    require(sorted(p[1:]) == list(range(1,n+1)), "invalid matching")
    cost = sum(c[i-1][j-1] for j,i in enumerate(p[1:],1))
    require(all(u[i]+v[j] <= x for i,row in enumerate(c,1)
                for j,x in enumerate(row,1)), "infeasible assignment dual")
    require(cost == sum(u[1:])+sum(v[1:]), "assignment duality gap")
    return cost


def extrema(c):
    return minimum(c), -minimum([[-v for v in row] for row in c])


def integral(z, l, r):
    return max(0, min(r,z)-l)


def contrast(x, l, r):
    return integral(x[1],l,r) - integral(x[2],l,r)


def shared(x,y):
    l, r = max(x[0],y[0]), min(x[3],y[3])
    return contrast(y,l,r) - contrast(x,l,r)


def common(x,y):
    return max(0,min(x[3],y[3]) - max(x[0],y[0]))


def unlinked(a,b):
    return extrema([[shared(x,y) for y in b] for x in a])


def anchored(a,b):
    """Fix B,O slots. The two remaining assignment problems separate within each stratum."""
    spans = [(max(x[0],y[0]),min(x[3],y[3])) for x,y in zip(a,b,strict=True)]
    low = high = 0
    for side, sign in ((a,-1),(b,1)):
        strata = defaultdict(list)
        for i,x in enumerate(side):
            strata[x[0],x[3]].append(i)
        for ids in strata.values():
            lower, upper = extrema([[sign*contrast(side[i],*spans[j]) for j in ids]
                                    for i in ids])
            low += lower
            high += upper
    return low, high

def quick(g0,h0,g1,h1):
    return (-min(g0+h0,g1-h1), min(g0-h0,g1+h1))


def binary_bounds(a,b,k=None):
    """Select top and bottom gain labels. This avoids storing a large binary cost matrix."""
    def counts(side):
        v = [m-c for z,m,c,o in side if o>z]
        return len(v), sum(v), v.count(-1), v.count(1)

    def limits(s,j):
        g,h,neg,pos = s
        return -min(j,neg,g-h-j), min(j,pos,g+h-j)

    x,y = counts(a),counts(b)
    start = max(0,x[0]+y[0]-len(a))
    stop = min(x[0],y[0])
    if k is not None:
        require(start <= k <= stop, "infeasible overlap")
        start = stop = k
    lower, upper = 2*len(a)+1, -2*len(a)-1
    for j in range(start,stop+1):
        xl,xh = limits(x,j)
        yl,yh = limits(y,j)
        lower = min(lower,yl-xh)
        upper = max(upper,yh-xl)
    return lower,upper


def one_group(a,b,mode):
    """Scale the decimal scores to integers for the matching and sum exactly."""
    n = len(a)
    require(n and len(b)==n, "nonempty equal sizes required")
    unit = math.lcm(*(z.denominator for side in (a,b) for x in side for z in x))
    a,b = [[tuple(int(t*unit) for t in row) for row in side] for side in (a,b)]
    terms = []
    for side in (a,b):
        g = sum(max(0,x[3]-x[0]) for x in side)
        h = sum(contrast(x,x[0],x[3]) for x in side)
        terms.extend([g,h])
    bounds = {"A": quick(*terms)}
    bounds["U"] = binary_bounds(a,b) if unit==1 else unlinked(a,b)
    if mode != "none":
        overlap = sum(common(x,y) for x,y in zip(a,b,strict=True))
        terms.append(overlap)
        bounds["P"] = binary_bounds(a,b,overlap) if unit==1 else anchored(a,b)
    if mode == "full":
        s = sum(shared(x,y) for x,y in zip(a,b,strict=True))
        bounds["L"] = (s,s)
    validate_ranges(bounds)
    def norm(z):return F(z,unit*n)
    return tuple(map(norm,terms)), {k:tuple(map(norm,v)) for k,v in bounds.items()}


def validate_ranges(bounds):
    previous = None
    for lo,hi in bounds.values():
        require(lo<=hi, "reversed endpoints")
        if previous is not None:
            require(previous[0] <= lo and hi <= previous[1], "non-nested intervals")
        previous = lo,hi


def direction(x):
    a,b = x
    if a>0:return "+"
    if b<0:return "-"
    if a==b:return "zero"
    return "open"


def audit(rows,mode="full"):
    widths,pairs = validate(rows,mode)
    groups = [one_group(a,b,mode) for a,b in pairs]
    def average(items):
        return tuple(sum(col,F(0))/len(groups) for col in zip(*items,strict=True))
    t = average([x for x,_ in groups])
    delta = t[3]-t[1]
    limits = {"Q": quick(*t[:4])}
    for k in groups[0][1]:
        limits[k] = average([d[k] for _,d in groups])
    validate_ranges(limits)
    releases = {}
    for key,s in limits.items():
        e = (delta-s[1],delta-s[0])
        releases[key] = dict(information=MEANING[key], S=s, E=e,
                             direction_S=direction(s), direction_E=direction(e))
    out = dict(widths=widths, groups=len(groups), requests=sum(len(x) for x,_ in pairs),
               binary=all(t in (0,1) for pair in pairs for side in pair for row in side for t in row),
               weighting="equal groups, equal requests within each",
               mode=mode, low=dict(G=t[0],H=t[1]), high=dict(G=t[2],H=t[3]),
               delta=delta, releases=releases)
    if mode!="none":out["overlap"] = t[4]
    return out


def print_summary(report):
    print(f"Requests {report['requests']}, groups {report['groups']}. "
          f"High minus low H = {100*float(report['delta']):+.4f} points.")
    print("Equal group weights. Endpoints are in points on the full panel.")
    print("Direction uses exact values before rounding. 'open' means an interval touches or crosses zero.")
    print("    Same gains (S)             Entry and exit (E)")
    for key,rec in report["releases"].items():
        def show(k):
            low,high = rec[k]
            return (f"[{100*float(low):8.4f},{100*float(high):8.4f}] "
                    f"{rec['direction_'+k]:>4}")
        print(f"{key}   {show('S')}   {show('E')}   {rec['information']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path,help="group,width,B,M,C,O with optional request or bo_request")
    p.add_argument("--summary",action="store_true",help="display results in points")
    args = p.parse_args()
    try:
        with args.csv.open(encoding="utf-8-sig",newline="") as f:
            out = audit(*csv_rows(f))
    except (csv.Error,ValueError,OSError) as e:
        p.error(str(e))
    if args.summary:
        return print_summary(out)
    json.dump(out,sys.stdout,indent=2,default=str,allow_nan=False)
    print()


if __name__=="__main__":
    main()
