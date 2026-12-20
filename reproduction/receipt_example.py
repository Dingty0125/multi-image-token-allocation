"""Reconstruct the paired-receipt example using only Python and anonymous grades."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys
import overlap_audit
import release_bounds

DATA = Path(__file__).resolve().parent / "data" / "receipts"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(size):
    name = "rktrain" + size
    with gzip.open(DATA / (name + ".json.gz"), "rt", encoding="utf8") as f:
        d = json.load(f)
    require(d["name"] == name and d["groups"] == 186, "unexpected panel")
    require(d["columns"] == ["B","M0","M1","C0","C1","O0","O1"], "unexpected order")
    require(d["rates"] == ["n1","n2","n3","n4","f1","f2","f3"], "unexpected widths")
    require(Counter(r["group"] for r in d["examples"]) == Counter({g:8 for g in range(186)}),
            "expected eight requests per receipt pair")
    for key, r in enumerate(d["examples"]):
        # The selector's predicted slot chooses the relevant output columns.
        # The source annotations never choose an arm.
        i = r["slot"]
        require(i in (0,1) and len(r["score"]) == 49, "invalid selection or grades")
        for rate, width in (("f1",96), ("n4",384)):
            base = 7 * d["rates"].index(rate)
            grades = tuple(r["score"][base+a] for a in (0,1+i,3+i,5+i))
            require(all(v in (0,1) for v in grades), "expected binary grades")
            yield (str(r["group"]),str(key),width,*grades)


def units(n, interval):
    values = tuple(q*n for q in interval)
    require(all(v.denominator == 1 for v in values), "noninteger total")
    return tuple(map(int, values))


def compute(size):
    records = list(rows(size))
    low = {(g,k):r for g,k,w,*r in records if w==96}
    high = {(g,k):r for g,k,w,*r in records if w==384}
    n = len(high)
    require(low.keys()==high.keys() and n==1488, "incomplete pairing")
    tabs = []
    for data in (low, high):
        gains = {key:(m,c) for key,(b,m,c,o) in data.items() if b==0 and o==1}
        overall = sum(m-c for b,m,c,o in data.values())
        cells = Counter(gains.values())
        net = cells[1,0]-cells[0,1]
        tabs.append((gains,overall,net,cells))
    a,b = tabs[0][0],tabs[1][0]
    common = a.keys() & b.keys()
    transitions = Counter((a[k],b[k]) for k in common)
    shared = sum((b[k][0]-b[k][1])-(a[k][0]-a[k][1]) for k in common)
    moved = sum(b[k][0]-b[k][1] for k in b.keys()-a.keys())
    moved -= sum(a[k][0]-a[k][1] for k in a.keys()-b.keys())
    net = tabs[1][2]-tabs[0][2]
    require(net==shared+moved, "signed changes do not add up")

    # Compute endpoints twice, with and without access to the original records.
    full = overlap_audit.audit(records)
    limits = {}
    for info in ("U","F","K"):
        compact = release_bounds.build(records, "full", info)
        reread = release_bounds.evaluate(json.loads(json.dumps(compact)))
        require(n*reread["delta"]==net, "change differs after removing links")
        limits[info] = units(n,reread["S"])
    for info in ("U","P","L"):
        bound = units(n, full["releases"][info]["S"])
        require(limits.setdefault(info,bound)==bound, "separate-table endpoints disagree")
    require(limits["K"]==limits["P"], "binary count differs from B and O links")
    require(limits["L"]==(shared,shared), "linked value differs")
    overlap_audit.validate_ranges(limits)
    return dict(high=tabs[1][1:], common=len(common), forward=transitions[(0,1),(1,0)],
                reverse=transitions[(1,0),(0,1)], net=net, same=shared, entry_exit=moved,
                limits=limits, totals=tuple(map(sum,zip(*high.values()))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", choices=("3","7"), help="print paired CSV for one reader and exit")
    a = p.parse_args()
    if a.rows:
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(("group","request","width","B","M","C","O"))
        out.writerows(rows(a.rows))
        return
    print("186 receipt pairs, 1,488 requests per reader. Fixed total, amount grades.")
    print("M changes weights. C changes sites with equal image sums. Positive favors M.")
    for size in ("7","3"):
        v = compute(size)
        overall, net, c = v["high"]
        b,m,s,o = v["totals"]
        require(m-s==overall and c[1,0]-c[0,1]==net, "totals differ from margins")
        print(f"\n{size}B at 384 sites. M minus C overall {overall:+d}, on gains {net:+d}.")
        print(f"  Correct overall. B {b}, M {m}, C {s}, O {o}.")
        print(f"  Correct on gains. M {c[1,0]+c[1,1]}, C {c[0,1]+c[1,1]}.")
        print(f"  {sum(c.values())} gains. M only {c[1,0]}, C only {c[0,1]}, both {c[1,1]}, neither {c[0,0]}.")
        print(f"96 to 384 sites. {v['common']} common gains, {v['forward']} C-only to M-only, {v['reverse']} reverse.")
        print(f"  Change in signed units {v['net']:+d} = same {v['same']:+d} plus entry/exit {v['entry_exit']:+d}.")
        print("  Attainable limits on the same-gain term in signed units")
        for label, (lo,hi) in zip(("Separate","Any","Count","B and O","All links"),
                                  v["limits"].values(), strict=True):
            print(f"    {label:9s} [{lo:+d},{hi:+d}]")


if __name__ == "__main__":
    main()
