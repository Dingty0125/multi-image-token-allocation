"""Build the reported curves from anonymous request-level assessments.

Run with python -B figures/series.py beside the reproduction directory. The
source grade order is explicitly checked before selecting the predicted slot.
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import isclose
from pathlib import Path
from statistics import fmean
import gzip
import json

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "reproduction" / "data"
IN = HERE / "inputs"
FIELDS = ("score", "exact")
READERS = ("3", "7")
SETS = ("kheval", "kceval", "kdeval", "rktrain")
SCHEDULES = ("fixed", "native")
ARMS = "BMCO"


def load(key):
    return json.loads((IN / (key + ".json")).read_bytes())


def read(file):
    with gzip.open(DATA / (file + ".json.gz"), "rt") as f:
        return json.load(f)


def write(key, packet):
    raw = json.dumps(packet, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    dst = IN / (key + ".json")
    dst.write_text(raw)
    assert json.loads(dst.read_bytes()) == packet


def same(x, y):
    if not isclose(x, y, rel_tol=1.e-12, abs_tol=1.e-12):
        raise ValueError((x, y))


def source(key):
    sub = "receipts" if key.startswith("rk") else "rates"
    x = read(sub + "/" + key)
    assert x["name"] == key
    assert x["columns"] == ["B","M0","M1","C0","C1","O0","O1"]
    assert x["rates"] == ["n1","n2","n3","n4","f1","f2","f3"]
    assert set(r["group"] for r in x["examples"]) == set(range(x["groups"]))
    return x


def grades(x, field, tag):
    start = 7 * x["rates"].index(tag)
    for r in x["examples"]:
        s = r["slot"]
        assert s in (0,1) and len(r[field]) == 49
        values = tuple(r[field][start+j] for j in (0,1+s,3+s,5+s))
        assert all(0 <= t <= 1 for t in values)
        yield r["group"], values


def calculate(x, field, tag):
    groups = defaultdict(list)
    for group, t in grades(x, field, tag):
        b,m,c,o = t
        g = max(o-b,0)
        h = max(min(m,o)-b,0) - max(min(c,o)-b,0)
        groups[group].append((*t, g, h, max(b-o,0)))
    by_group = [tuple(map(fmean, zip(*row))) for row in groups.values()]
    v = dict(zip([*ARMS, "gain", "on_gains", "loss"], map(fmean, zip(*by_group)), strict=True))
    v["overall"] = v["M"] - v["C"]
    v["ratio"] = v["on_gains"]/v["gain"] if v["gain"] else None
    v["active"] = sum(row[4] > 0 for row in by_group)
    same(v["O"]-v["B"], v["gain"]-v["loss"])
    assert v["gain"] >= abs(v["on_gains"])-1.e-12
    return v


def curves():
    ratios = load("gain-ratios")
    panels = load("portable-panels")
    across = load("recovery-across")
    out = {"units":{}, "series": {f:{} for f in FIELDS}}
    checks = Counter()
    for dataset, reader in product(SETS, READERS):
        key = dataset + reader
        x = source(key)
        rows = x["examples"]
        n = 768 if x["dataset"] == "mp" else 384
        units = dict(groups=x["groups"], records=len(rows), sites_per_image=n,
                     preview_errors=sum(t["slot"] != t["annotated"] for t in rows))
        assert out["units"].setdefault(dataset, units) == units
        for f in FIELDS:
            path = {t:calculate(x,f,t) for t in x["rates"]}
            for mode in SCHEDULES:
                name = key + "." + mode
                tags = [mode[0]+str(i) for i in range(1,4)] + ["n4"]
                reference = ratios[f]["paths"][name]["levels"]
                assert set(reference) == set(tags)
                endpoint = panels[f]["panels"][key][mode]
                assert (len(rows),x["groups"]) == (endpoint["requests"],endpoint["groups"])
                series = []
                for step,t in enumerate(tags,1):
                    z = path[t]
                    orig = reference[t]
                    k = step*n//4
                    assert orig["width"] == k
                    for term in ("overall","on_gains","ratio","gain","active"):
                        same(z[term],orig[term])
                    if step in (1,4):
                        independent = endpoint["levels"][str(k)]
                        same(z["on_gains"],independent["on_gains"])
                        same(z["loss"],independent["strata"]["loss"]["mass"])
                        for arm in ARMS:
                            same(z[arm],independent["grades"][arm])
                            checks["endpoint arms"] += 1
                    if step > 1:
                        gap = ratios[f]["adjacent"]["terms"][name+"."+str(step-1)]
                        same(z["on_gains"]-series[-1]["on_gains"],gap["estimate"])
                    series.append(dict(width=k, tag=t, **z))
                    checks["rows"] += 1
                change = across[f]["change"]["terms"][name+".change"]
                parts = across[f]["components"]["terms"]
                same(series[3]["on_gains"]-series[0]["on_gains"],change["estimate"])
                same(parts[name+".composition"]["estimate"]+parts[name+".shared"]["estimate"],
                     change["estimate"])
                same(series[3]["ratio"]-series[0]["ratio"],ratios[f]["ratios"]["terms"][name]["estimate"])
                out["series"][f][name] = series
                checks["paths"] += 1
            assert out["series"][f][key+".fixed"][-1] == out["series"][f][key+".native"][-1]
        if reader == "7":
            anchor = source(dataset+"3")["examples"]
            for a,b in zip(anchor, rows, strict=True):
                for term in ("slot","group","annotated"):
                    assert a[term] == b[term]
    assert checks == {"endpoint arms":256, "paths":32,"rows":128}
    print("Reconstructed series", dict(checks), out["units"])
    write("series",out)


def certificate():
    # The binary code uses B,O,M,C in descending bit significance.
    rows = list(grades(source("rktrain7"), "score", "n4"))
    assert len(rows) == 1488 and all(g == i//8 for i,(g,t) in enumerate(rows))
    observed = [8*b+4*o+2*m+c for _,(b,m,c,o) in rows]
    assert all(type(i) is int for i in observed)
    margin = load("success-margins")["7.score.original.n4"]
    assert [observed.count(j) for j in range(16)] == margin["input"]
    witnesses = read("switches/signed-gain")
    assert [w["value"] for w in witnesses] == margin["combined"]["witness"] == margin["combined"]["outer"]
    observed_blocks = [sorted(observed[i:i+8]) for i in range(0,len(rows),8)]
    alternatives = [[[j for j,c in enumerate(line) for _ in range(c)] for line in w["table"]]
                    for w in witnesses]
    packets = [alternatives[0], observed_blocks, alternatives[1]]
    records, prior = [], None
    for blocks in packets:
        codes = ["".join(format(j,"X") for j in b) for b in blocks]
        assert len(codes) == 186 and all(len(b) == 8 for b in codes)
        t = [[int(c,16) for c in b] for b in codes]
        assert t == blocks
        pooled = [i for block in t for i in block]
        # Both marginal and linked B,O constraints are checked within each pair.
        group = [(Counter(i//4 for i in v),[sum(bool(i&mask) for i in v) for mask in [8,4,2,1]]) for v in t]
        joint = [Counter(i&mask for i in pooled) for mask in [12,10,9,6,5,3]]
        if prior is not None:
            assert prior == (group,joint)
        prior = (group,joint)
        cells = [pooled.count(j) for j in (4,5,6,7)]
        totals = {a:sum(bool(i&mask) for i in pooled) for a,mask in zip("BOMC",[8,4,2,1])}
        records.append(dict(cells=cells, net=cells[2]-cells[1], totals=totals,codes=codes))
    d = records[1]
    assert d["net"] == margin["observed"]["net"]
    assert d["cells"] == [margin["observed"][a] for a in ("neither","only_C","only_M","both")]
    assert d["totals"]["M"]-d["totals"]["C"] == margin["overall"]
    p = margin["input"]
    assert [r["net"] for r in records[::2]] == margin["combined"]["outer"]
    report = dict(rows=records, requests=sum(p), histogram=p, groups=len(observed_blocks),
                  gains=sum(p[4:8]), losses=sum(p[8:12]), overall=margin["overall"])
    print("Certified rows", [(r["cells"],r["net"]) for r in records])
    write("certificate",report)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without optimization.")
    curves()
    certificate()
