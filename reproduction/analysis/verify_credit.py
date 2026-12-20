"""Check missed-credit bounds and every witness with only the standard library.

No imports from the estimator. For each input, check the scalar optimum by
projecting one grade and trying two endpoints for the other. Independently
verify the weighted optimum at both claimed ratios and at one half.
"""
import argparse
from fractions import Fraction as F
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

STEPS = "0 1 2 4 8 12 14 15 16".split()
ARMS = [a + s for a in "UX" for s in STEPS] + ["V8", "V14", "Hard16"]
GRADES = ("ANLS", "exact", "literal", "exact_literal")
FLAGS = ("recorded", "first_or_cap", "tie_or_cap")
ZERO, ONE = F(0), F(1)


def project(value, endpoints):
    lo, hi = endpoints
    return min(hi, max(lo, value))


def linear(o, b, r, t):
    # At a threshold the improvement is either covered by r, or missed.
    covered = max(min(o, r)-b, ZERO)
    return (1-t)*max(o-b, ZERO) - covered


def extrema(intervals, t, high):
    """Closed form for extrema of missed minus t times gross gain."""
    assert ZERO <= t <= ONE
    o, b, r = intervals
    if high:
        baseline = project(r[0], b)
        return max(linear(v, baseline, r[0], t) for v in o)
    fetch = project(r[1], o)
    return min(linear(fetch, v, r[1], t) for v in b)


def validate(rows, summary):
    """rows contains (weight, three intervals, observed deficit, any relevant flag)."""
    mass = sum(w for w, *_ in rows)
    assert mass > 0 and all(w > 0 for w, *_ in rows)
    assert len(rows) == summary["inputs"]
    assert set(summary) == {"inputs", "forced", "full", "G_min", "L_min", "covered", "lead_max",
                            "lead_min", "majority", "share", "joint"}
    certain = [(w, amount) for w, _, amount, flag in rows if amount > 0 and not flag]
    assert len(certain) == summary["forced"]
    assert sum(amount == 1 for _, amount in certain) == summary["full"]
    lost = sum(w*v for w, v in certain) / mass
    assert lost == F(summary["L_min"])
    guaranteed, lead = ZERO, ZERO
    for w, (o, b, r), *_ in rows:
        guaranteed += w*max(ZERO, o[0]-b[1])
        lead -= w*min(o[1]-b[0], o[1]-r[0])
    assert guaranteed/mass == F(summary["G_min"])
    assert lead/mass == F(summary["lead_min"])
    upper = sum(w*max(b[1]-o[0], r[1]-o[0]) for w, (o, b, r), *_ in rows)
    assert upper/mass == F(summary["lead_max"])
    assert summary["joint"] is (lead > 0 and len(certain) > 0)

    def optimum(t, high):
        return sum(w*extrema(intervals, t, high) for w, intervals, *_ in rows)
    assert optimum(ZERO, False) == lost * mass
    # L-G is the negative of covered gain. Reverse the two extrema.
    covered = [-optimum(ONE, high)/mass for high in (True, False)]
    assert list(map(F, summary["covered"])) == covered
    half = [2 * optimum(F(1, 2), h) / mass for h in (False, True)]
    assert list(map(F, summary["majority"])) == half
    if guaranteed == 0:
        assert summary["share"] is None
        return
    assert len(summary["share"]) == 2
    left, right = [F(s["t"]) for s in summary["share"]]
    assert ZERO <= left <= right <= ONE
    for i, sig in enumerate(summary["share"]):
        t = F(sig["t"])
        high = i == 1
        assert optimum(t, high) == 0
        total, gap = ZERO, ZERO
        for code, (w, pair, _, _) in zip(sig["witness"], rows, strict=True):
            assert code in "0123456789abcdefghijklmnopqrstuvwxyz"
            p, q = divmod(int(code, 36), 6)
            o, b, r = pair
            a, d = (o+b+r)[p], (o+b+r)[q]
            assert o[0] <= a <= o[1] and b[0] <= d <= b[1]
            # All other free reuse credits take 0 for the upper ratio, 1 for the lower.
            best = r[0] if high else r[1]
            g = max(a-d, ZERO)
            l = g - max(ZERO, min(best, a)-d)
            assert ZERO <= l <= g
            assert l-t*g == extrema(pair, t, high)
            total += w*g
            gap += w*l
        assert total/mass == F(sig["G"]) and gap/mass == F(sig["L"])
        assert total > 0 and gap == total*t
        assert (t < F(1, 2)) == (half[i] < 0)
        assert (t == F(1, 2)) == (half[i] == 0)


def grades(records, grade):
    """Use the stored grade per original row. Average after binarizing for exact match."""
    assert 1 <= len(records) <= 5 and grade in GRADES
    column = int(grade in ("literal", "exact_literal"))
    exact = grade in ("exact", "exact_literal")
    total = 0.0
    for item in records:
        assert len(item) == 8 and item[2:] == records[0][2:]
        assert all(isfinite(x) and (x == 0 or 0.5 <= x <= 1) for x in item[:2])
        n, cap, first, any_tie, reserved, blank = item[2:]
        assert type(n) is int and 1 <= n <= 32 and (not cap or n == 32)
        assert all(type(x) is int and x in (0, 1) for x in item[3:])
        assert first <= any_tie and reserved + blank <= 1
        assert not (reserved or blank) or item[0] == 0
        assert item[0] == item[1] or (reserved and item[1] > 0)
        v = item[column]
        total += float(v == 1) if exact else v
    return F(total/len(records))


def input_rows(scan, saved, name):
    mp = name == "long"
    seen = 0
    for f, block in zip(scan[name], saved[name], strict=True):
        assert f["file"] == block["file"]
        number = len(f["scores"])
        n = scan["denominators"][f["unit"]] if mp else number
        assert n >= number > 0
        for scores, labels, record in zip(f["scores"], f["targets"], block["records"], strict=True):
            assert all(isfinite(v) for v in scores)
            top = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:2]
            assert sorted(top) == record["ordered"]
            assert record["winner"] == int(top[0] > top[1])
            replies = record["answers"]
            assert len(replies) == 21 and all(len(x) == len(labels) for x in replies)
            yield F(1, n), dict(zip(ARMS, replies, strict=True))
            seen += 1
    assert (len(scan[name]), seen) == ((398, 1918) if mp else (121, 475))


def project_row(w, scores, answers, tag):
    kept = [a for a in ARMS if a[0] in "UX"]
    rest = [a for a in kept if a != "U8"]
    free = set()
    if tag != "recorded":
        flag = 4 if tag == "first_or_cap" else 5
        free = {a for a in [*kept, "V14"] if answers[a][0][3] or answers[a][0][flag]}
    def limits(a):
        return (ZERO, ONE) if a in free else (scores[a], scores[a])
    f = limits("V14")
    base = limits("U8")
    best = tuple(max(limits(k)[i] for k in rest) for i in (0, 1))
    return w, (f, base, best), scores["V14"]-max(scores[k] for k in kept), bool(free)


def compare(reference, summary, grade):
    def close(a, b):
        assert abs(float(F(a)) - b) < 1e-12, (a, b)
    nominal = summary["recorded"]
    saved = reference["scores"][grade]
    close(nominal["L_min"], saved["L"])
    close(nominal["G_min"], saved["G"])
    close(nominal["lead_min"], saved["Z"]-saved["O"])
    close(nominal["covered"][0], saved["U_gain"]+saved["X_gain"])
    close(nominal["covered"][1], saved["G"]-saved["L"])
    if saved["G"] > 0:
        close(nominal["share"][0]["t"], saved["ratios"]["L/G"])
    if grade == "ANLS":
        info = saved["changes"]
        i, j = map(info["actions"].index, ("V14", "Z"))
        assert nominal["forced"] == info["higher_count"][i][j]
        for tag in FLAGS[1:]:
            lim = reference["stress"][tag]["limits"]
            close(summary[tag]["lead_min"], -lim["O-Z"][1])
            close(summary[tag]["lead_max"], -lim["O-Z"][0])
            for a, b in zip(summary[tag]["majority"], lim["2L-G"], strict=True):
                close(a, b)


def audit(scan, saved, result, reference):
    assert saved["actions"] == ARMS
    payload = json.dumps(scan, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    assert sha256(payload).hexdigest() == saved["physical"]
    verified = 0
    for panel in ("long", "external"):
        source = list(input_rows(scan, saved, panel))
        assert sum(row[0] for row in source) == (F(358794655, 1105104) if panel == "long" else 121)
        for grade in GRADES:
            rows = [(w, {a: grades(v, grade) for a, v in d.items()}, d) for w, d in source]
            summary = result["panels"][panel][grade]
            assert set(summary) == set(FLAGS)
            for tag in FLAGS:
                cells = [project_row(*row, tag) for row in rows]
                validate(cells, summary[tag])
                verified += 1
            compare(reference["panels"][panel], summary, grade)
    return verified


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("comparison", type=Path, help="output of analysis.fetch_application")
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "transfer")
    arg = parser.parse_args()
    raw = {k: (arg.data/k).read_bytes() for k in ("physical.json.gz", "fetch-answers.json.gz")}
    report = json.loads(arg.report.read_bytes())
    assert report["sha256"] == {k: sha256(v).hexdigest() for k, v in raw.items()}
    n = audit(*(json.loads(gzip.decompress(x)) for x in raw.values()),
              report, json.loads(arg.comparison.read_bytes()))
    print("Verified", n, "sets of bounds and all ratio witnesses")
