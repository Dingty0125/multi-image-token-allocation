"""One original prompt per photo request. Exact stratified empirical laws for QP.

This retrospective audit keeps all source experiments separate, then revisits
their joint point estimate at two weights. Counts, including extrema, use
integer units. Repeated copies of a pair share outcomes. No new inference.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"data"
PANELS = {"familiar": ("photo_match/fmseen7", "familiar", 136, 8),
          "single": ("photo_match/fmnew7", "single", 157, 4),
          "two": ("factor/fxtext7", "text", 226, 8),
          "U": ("hint/hteval7", "hint", 174, 4)}
# B, O, C at P (counts), M at Q (suffix). Use the original prediction.
COLS = ((4, 8, 7, 14), (4, 0, 1, 12))
TARGETS = ("all", "gain")
KINDS = ("recorded", "low", "high")


def observations(root, key):
    file, name, n, size = PANELS[key]
    data = json.loads(gzip.decompress((root/(file+".json.gz")).read_bytes()))
    assert data["panel"] == name and data["blocks"] == n and data["exchange"] == "all"
    assert data["name"] == file.split("/")[-1]
    records = data["examples"]
    if name == "hint":
        assert len(records) == n*size*4
        assert all(r["word"] == j%4 for j, r in enumerate(records))
        records = records[::4]
    assert len(records) == n*size
    for j, row in enumerate(records):
        g, rem = divmod(j, size)
        f, i = divmod(rem, size//2)
        assert (row["group"], row["display"], row["iteration"]) == (g, f, i)
        # Opposite polarities of each cue share scores, and truth flips.
        assert row["preview"] == records[j ^ 1]["preview"]
        assert row["annotated"] == 1-records[j ^ 1]["annotated"]
        x, y = row["preview"]
        assert math.isfinite(x) and math.isfinite(y)
        slot = int(y < x if i%2 else y > x)
        assert slot == row["slot"]
        readings = []
        for layout in ("primary", "exchange"):
            raw = row[layout]
            for field in ("score", "cap", "tie"):
                v = raw[field]
                assert len(v) == 18 and all(type(a) is int and a in (0,1) for a in v)
                assert v[:9:4] == v[9::4]
            readings.append(tuple((raw["score"][k], raw["cap"][k] | raw["tie"][k])
                                  for k in COLS[slot]))
        assert readings[0] == readings[1]
        yield g, int(slot != row["annotated"]), readings[0]


def gap(b, o, k, s):
    return s-k, (1-b)*o*(s-k)


def groups(key, root=ROOT):
    n, size = PANELS[key][-2:]
    triples = {t: [[0, 0, 0] for _ in range(n)] for t in TARGETS}
    counts = {t: [0]*4 for t in TARGETS}
    misses = missed_gains = 0
    for g, wrong, row in observations(root, key):
        b,o,k,s = (v for v, _ in row)
        gain = (1-b)*o
        counts["all"][2*k+s] += 1
        counts["gain"][2*k+s] += gain
        misses += wrong
        missed_gains += wrong*gain
        choices = [(0,1) if mark else (v,) for v, mark in row]
        possible = list(zip(*(gap(*x) for x in product(*choices)), strict=True))
        for t, v, span in zip(TARGETS, gap(b,o,k,s), possible, strict=True):
            a = triples[t][g]
            a[0] += v
            a[1] += min(span)
            a[2] += max(span)
    assert sum(counts["all"]) == n*size
    for k in TARGETS:
        assert counts[k][1]-counts[k][2] == sum(t[0] for t in triples[k])
    return dict(pairs=n, requests=n*size, misses=misses, missed_gains=missed_gains,
                cells=counts), triples


def mult(p, q):
    out = [0]*(len(p)+len(q)-1)
    for i, v in enumerate(p):
        for j, w in enumerate(q):
            out[i+j] += v*w
    return out


def law(histograms):
    """Count draws via A D' = B D for D = product(P_i ** n_i), with support shifted."""
    offset, base, total = 0, 1, 1
    a, b = [1], [0]
    width = 0
    for hist in histograms:
        assert hist and all(type(v) is int and v>0 for v in hist.values())
        lo, n = min(hist), sum(hist.values())
        p = [hist.get(k, 0) for k in range(lo, max(hist)+1)]
        deriv = [n*i*p[i] for i in range(1, len(p))] or [0]
        # Product rule, including constant polynomials.
        x, y = mult(b,p), mult(a,deriv)
        b = [u+v for u,v in zip(x+[0]*(len(y)-len(x)), y+[0]*(len(x)-len(y)), strict=True)]
        a = mult(a,p)
        offset += n*lo
        total *= n**n
        width += n*(len(p)-1)
        base *= p[0]**n
    coeff = [base]
    for j in range(1, width+1):
        num = sum((b[i-1]-(j-i)*a[i])*coeff[j-i] for i in range(1,min(j+1,len(a))))
        value, rem = divmod(num, j*a[0])
        assert value >= 0 and rem == 0
        coeff.append(value)
    assert sum(coeff) == total
    return {offset+j:v for j,v in enumerate(coeff) if v}


def empirical(histograms):
    mass = law(histograms)
    n = sum(mass.values())
    s = sum(sum(k*v for k, v in hist.items()) for hist in histograms)
    variance = sum(sum(k*k*v for k,v in hist.items())
                   - F(sum(k*v for k,v in hist.items())**2, sum(hist.values()))
                   for hist in histograms)
    assert sum(k*v for k,v in mass.items()) == n*s
    assert sum((k-s)**2*v for k,v in mass.items()) == n*variance
    dist = Counter()
    for k,v in mass.items():
        dist[abs(k-s)] += v
    prev = 0
    for r in sorted(dist):
        if (prev+dist[r])*20 >= n*19:
            break
        prev += dist[r]
    return dict(observed=s, variance=str(variance), radius=r, below=prev, through=prev+dist[r],
                support=[min(mass),max(mass)], total=n,
                positive=sum(v for k,v in mass.items() if k>0),
                negative=sum(v for k,v in mass.items() if k<0),
                hist=[sorted([k,v] for k,v in h.items()) for h in histograms])


def summarize(raw, weights):
    out = {}
    for t in TARGETS:
        results = {}
        for j, mode in enumerate(KINDS):
            inputs = [Counter(v[j]*w for v in raw[tag][t]) for tag, w in weights.items()]
            results[mode] = empirical(inputs)
        out[t] = results
    n = out["all"]["recorded"]["total"]
    # Same draws for both events, no independence between signs required.
    joint = {}
    for label, pos, neg in (("observed", "recorded", "recorded"), ("forced", "low", "high")):
        a = out["all"][pos]["positive"]
        b = out["gain"][neg]["negative"]
        joint[label] = dict(lower=max(0,a+b-n), upper=min(a,b), total=n)
    out["opposite"] = joint
    return out


def changes(b, o, k, s):
    """Replacement accounting and two example prices. Recount gains."""
    g = (1-b)*o
    terms = {"S-K on 00": (1-b)*(1-o)*(s-k), "S-K elsewhere": max(b,o)*(s-k)}
    for name, z in (("S", s), ("K", k)):
        terms[name] = z-o
        terms[name+" adds"] = z*(1-o)
        terms[name+" misses"] = g*(1-z)
        terms[name+" loses other"] = b*o*(1-z)
        terms[name+" triple"] = z-o-2*g*(1-z)
    return terms


def account(keys, root=ROOT):
    # Columns and rows in ascending bit order. Extrema are per term.
    cells = [[0]*4 for _ in range(4)]
    totals = {k:[0]*3 for k in changes(0,0,0,0)}
    for key in keys:
        for _, _, row in observations(root, key):
            b,o,k,s = (v for v, _ in row)
            cells[2*b+o][2*k+s] += 1
            choices = [(0,1) if mark else (v,) for v,mark in row]
            outcomes = [changes(*u) for u in product(*choices)]
            for term, v in changes(b,o,k,s).items():
                values = [r[term] for r in outcomes]
                agg = totals[term]
                agg[0] += v
                agg[1] += min(values)
                agg[2] += max(values)
            # Both required extremes for one competitor can occur together.
            for name in ("S","K"):
                for d in (1,-1):
                    assert min(d*(r[name]-r[name+" misses"]) for r in outcomes) == (
                        min(d*r[name] for r in outcomes) + min(-d*r[name+" misses"] for r in outcomes))
    moves = {}
    for label in ("S","K"):
        n = totals[label]
        g = totals[label+" misses"]
        assert n[0] == totals[label+" adds"][0]-g[0]-totals[label+" loses other"][0]
        assert totals[label+" triple"] == [n[j]-2*g[h] for j,h in enumerate((0,2,1))]
        if min(n)>0 and min(g)>0:
            moves[label] = [str(1+F(n[j],g[h])) for j,h in enumerate((0,2,1))]
    return dict(by_anchor=cells, changes=totals, crossing=moves)


def analyze(root=ROOT):
    if not __debug__:
        raise RuntimeError("enable assertions")
    info, raw = {}, {}
    for k in PANELS:
        info[k], raw[k] = groups(k, root)
    panels = {k: dict(**v, **summarize(raw, {k:1})) for k,v in info.items()}
    joint = {}
    for method in ("requests", "pairs"):
        w = {k: 8//PANELS[k][-1] if method == "pairs" else 1 for k in info}
        cells = {t: [sum(w[k]*r["cells"][t][j] for k,r in info.items()) for j in range(4)]
                 for t in TARGETS}
        result = summarize(raw, w)
        dropped = {k: {t: sum((v["cells"][t][1]-v["cells"][t][2])*w[m]
                              for m,v in info.items() if m!=k) for t in TARGETS} for k in info}
        for t, c in cells.items():
            assert c[1]-c[2] == result[t]["recorded"]["observed"]
        joint[method] = dict(weights=w, cells=cells, exclusions=dropped, **result)
    trade = {key:account([key], root) for key in PANELS}
    trade["requests"] = account(PANELS, root)
    for key, entry in trade.items():
        c = entry["by_anchor"]
        r = panels[key] if key in panels else joint[key]
        assert c[1] == r["cells"]["gain"]
        assert [sum(z) for z in zip(*c, strict=True)] == r["cells"]["all"]
        a = entry["changes"]
        assert a["S"][0]-a["K"][0] == r["all"]["recorded"]["observed"]
        assert a["K misses"][0]-a["S misses"][0] == r["gain"]["recorded"]["observed"]
    return dict(panels=panels, joint=joint, replacement=trade)


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, sort_keys=True))
