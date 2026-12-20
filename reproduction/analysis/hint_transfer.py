"""Cross frozen correction sets with all four recorded preview wordings.

All intervals are scalar endpoints for flagged grades, not sampling intervals.
Use the stored preview decision to choose both the row and the word.
"""
import gzip
import json
import numpy as np

from analysis import hint

WORDS = tuple(hint.TEXTS)
NAMES = (*hint.LABELS, "PP", "QQ", "QP", "shift")


def measure(v):
    """v has columns for the eight three-bit settings in binary order."""
    pp, qq, qp = v[:, 3]-v[:, 4], v[:, 1]-v[:, 6], v[:, 1]-v[:, 4]
    return np.column_stack((v, pp, qq, qp, qq-pp))


def limits(y, flags):
    """Sharp per-request extrema. Each scalar has distinct physical variables."""
    lo, hi = np.where(flags, 0, y), np.where(flags, 1, y)
    def signed(m, c):
        p, q = m[:, 3]-c[:, 4], m[:, 1]-c[:, 6]
        return np.column_stack((m, p, q, m[:, 1]-c[:, 4]))
    low, high = signed(lo, hi), signed(hi, lo)
    return (np.column_stack((low, low[:, 9]-high[:, 8])),
            np.column_stack((high, high[:, 9]-low[:, 8])))


def summarize(mask, triple):
    totals = np.array([a[mask].sum(axis=0) for a in triple])
    assert (totals[0] >= totals[1]).all() and (totals[0] <= totals[2]).all()
    return dict(zip(NAMES, totals.T.tolist(), strict=True))


def compare(source, dest):
    # Distinct wordings have disjoint calls, even when observed counts agree.
    return {k: [w[0]-source[k][0], w[1]-source[k][2], w[2]-source[k][1]]
            for k, w in dest.items()}


def joint(mask, m, b):
    """Ordering 00, 01 (B only), 10 (M only), 11."""
    return np.bincount((2*m+b)[mask], minlength=4).tolist()


def selected_bounds(n, a, fn, fa, misses, change):
    """Only N supplies eligibility, and only A supplies the comparisons."""
    y = measure(a)
    lo, hi = limits(a, fa)
    g = (1-n[:, 0])*n[:, 7]
    low = g if not change else g*(~fn[:, 0])*(~fn[:, 7])
    high = g if not change else ((1-n[:, 0]) | fn[:, 0])*(n[:, 7] | fn[:, 7])

    def weighted(x, small, large):
        return [int(sum(g*x)),
                int(sum(np.minimum(low*small, high*small))),
                int(sum(np.maximum(low*large, high*large)))]

    one = np.ones(len(n), dtype=int)
    mask = weighted(one, one, one)
    errors = weighted(misses, misses, misses)
    out = {k: weighted(y[:, j], lo[:, j], hi[:, j]) for j, k in enumerate(NAMES)}
    for i, j, label in ((1, 0, "added"), (0, 1, "lost")):
        out[label] = weighted(a[:, i]*(1-a[:, j]), lo[:, i]*(1-hi[:, j]), hi[:, i]*(1-lo[:, j]))
    out["net"] = weighted(a[:, 1]-a[:, 0], lo[:, 1]-hi[:, 0], hi[:, 1]-lo[:, 0])
    assert out["net"][0] == out["added"][0]-out["lost"][0]
    return dict(size=mask, preview_misses=errors, outcomes=out)


def pair_sensitivity(scores, flags, neutral, group):
    """Empirical group law with all four requests and the fixed neutral gain mask."""
    from analysis.target_resampling import summary
    assert np.array_equal(group, np.repeat(np.arange(hint.N), 4))
    v = scores["A"]
    marked = flags["A"]
    bounds = limits(v, marked)
    observed = measure(v)
    values = {k: [x[:, NAMES.index(k)] for x in (observed, *bounds)]
              for k in ("PP", "QQ", "QP", "shift")}
    for word in ("A", "N"):
        m, b = scores[word][:, 1], v[:, 0]
        fm, fb = flags[word][:, 1], marked[:, 0]
        values[word+"_MQ_vs_A_B"] = [m-b, np.where(fm, 0, m)-np.where(fb, 1, b),
                                      np.where(fm, 1, m)-np.where(fb, 0, b)]
    result = {}
    for name, triple in values.items():
        x = np.column_stack(triple)*neutral[:, None]
        result[name] = summary(x.reshape(hint.N, 4, 3).sum(axis=1).tolist())
    return result


def layout(cov, raw):
    slot = cov["slot"]
    routes = hint.routes(slot)
    assert sorted(np.concatenate(list(routes.values()))) == list(range(4*hint.R))
    scores, flags, totals, eligibility = {}, {}, {}, {}
    correct = slot == cov["actual"]
    for word, indices in routes.items():
        def selected(k):
            return hint.factor.orient(raw[k][indices], slot)[0]
        y = scores[word] = selected("score").astype(int)
        marked = flags[word] = (selected("tie") | selected("cap")).astype(bool)
        totals[word] = (measure(y), *limits(y, marked))
        eligibility[word] = (y[:, 0] == 0) & (y[:, 7] == 1)

    def subset(mask):
        return dict(size=int(mask.sum()), pairs=int(np.unique(cov["group"][mask]).size),
                    miss=int((mask & ~correct).sum()),
                    answers={k: summarize(mask, v) for k, v in totals.items()})

    table = {}
    for source, mask in eligibility.items():
        row = subset(mask)
        fixed = row["answers"]
        row["changes"] = {k: ({j: [0]*3 for j in NAMES} if k == source else
                              compare(fixed[source], v)) for k, v in fixed.items()}
        table[source] = row

    n, a = eligibility["N"], eligibility["A"]
    B = scores["A"][:, 0]
    partitions = {"retained": n & a, "departures": n & ~a, "arrivals": ~n & a, "neither": ~n & ~a,
                  "depart_pass": n & ~a & (B == 1), "depart_fail": n & ~a & (B == 0),
                  "named_B_pass": n & (B == 1), "named_B_fail": n & (B == 0),
                  "right": n & correct, "wrong": n & ~correct}
    parts = {k: subset(m) for k, m in partitions.items()}
    intersections = {w: joint(n, scores[w][:, 1], B) for w in ("N", "A")}
    for key in WORDS:
        for t in NAMES:
            for x, u, v in (("N", "retained", "departures"), ("A", "retained", "arrivals"),
                            ("N", "named_B_pass", "named_B_fail"), ("N", "right", "wrong")):
                assert table[x]["answers"][key][t] == [
                    a+b for a, b in zip(parts[u]["answers"][key][t], parts[v]["answers"][key][t], strict=True)]
    bounds = {key: selected_bounds(scores["N"], scores["A"], flags["N"], flags["A"],
                                   (~correct).astype(int), relax)
              for key, relax in (("frozen", False), ("reselect", True))}
    assert all(bounds["frozen"]["outcomes"][k] == table["N"]["answers"]["A"][k] for k in NAMES)
    assert intersections["A"][2] == bounds["frozen"]["outcomes"]["added"][0]
    assert intersections["A"][1] == bounds["frozen"]["outcomes"]["lost"][0]
    cube = {}
    code = scores["N"][:, 1]*4 + scores["N"][:, 6]*2 + B
    for label, mask in (("all", n), ("retained", n & a), ("departures", n & ~a)):
        cube[label] = np.bincount(code[mask], minlength=8).tolist()
    assert sum(cube["all"][1::2]) == parts["named_B_pass"]["size"]
    empirical = pair_sensitivity(scores, flags, n, cov["group"])
    return dict(frozen=table, partitions=parts, MQ_against_named_B=intersections, named=bounds,
                N_MQ_CQ_A_B=cube, empirical=empirical)


def analyze(root=hint.ROOT):
    if not __debug__:
        raise RuntimeError("enable assertions")
    data = json.loads(gzip.decompress((root/"hint"/"hteval7.json.gz").read_bytes()))
    assert data["name"] == "hteval7" and data["blocks"] == 174 and data["exchange"] == "all"
    cov, raw, _ = hint.build(data["examples"])
    return {k: layout(cov, run) for k, run in raw.items()}


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, sort_keys=True))
