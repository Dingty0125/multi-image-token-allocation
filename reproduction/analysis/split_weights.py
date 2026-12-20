"""Independent suffix multipliers on fixed sites, from the tweval7 batch alone.

A flag frees one grade on a request. Every use of that grade, including
eligibility, shares its value in an assignment. Sharp ranges are marginal
for each signed total. Only the five predeclared terms on three sets enter
the empirical family, excluding the Familiar calibration pairs.
"""
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

from .matched_s import INDEX, Row, choices, include, projection
from .photo_pool import ROOT
from .policy_pairs import SIZES, TAGS, mass_band

ARMS = ("000", "Mask", "Keep", "Hard", "101", "X", "111", "Boost")
B, M, K, H, R, X, O, P = range(8)
assert INDEX == ((4, 14, 7, 16, 15, 6, 8, 5), (4, 12, 1, 10, 11, 2, 0, 3))
assert TAGS == ("familiar", "single", "two", "U")
assert [SIZES[t] for t in TAGS] == [(136, 8), (157, 4), (226, 8), (174, 4)]
SETS = ("all", "gain", "both_wrong")
MASKS = SETS + ("correct", "errors")
TERMS = {"Mask-101": ((M, 1), (R, -1)),
         "X-Boost": ((X, 1), (P, -1)),
         "Boost-101": ((P, 1), (R, -1)),
         "X-Mask": ((X, 1), (M, -1)),
         "interaction": ((X, 1), (P, -1), (M, -1), (R, 1))}
TESTS = tuple((term, m) for term in TERMS for m in SETS)
assert len(TESTS) == 15
# On the gain set, the deficit to 111 counts the corrections forfeited.
EXTRA = {"X-101": ((X, 1), (R, -1)),
         **{arm+"-111": ((i, 1), (O, -1)) for i, arm in enumerate(ARMS) if i != O}}
ACTIONS = {**TERMS, **EXTRA}


def unique(items):
    out = dict(items)
    if len(out) != len(items):
        raise ValueError("duplicate key in compact data")
    return out


def read(root=ROOT):
    raw = (root/"split_weights/tweval7.json.gz").read_bytes()
    src = json.loads(gzip.decompress(raw), object_pairs_hook=unique)
    assert set(src) == {"name", "panel", "blocks", "exchange", "examples"}
    assert type(src["blocks"]) is int
    assert (src["name"], src["panel"], src["blocks"], src["exchange"]) == ("tweval7", "menu", 693, "dev")
    assert type(src["examples"]) is list and len(src["examples"]) == 4220
    return src["examples"]


def rows(items):
    """Check the full pair schedule and label consistency across both displays."""
    assert len(items) == 4220
    fields = {"group", "display", "iteration", "slot", "swapped", "annotated", "consensus", "minimum"}
    offset = group = 0
    for tag in TAGS:
        n, size = SIZES[tag]
        swaps = 0
        for pair in range(n):
            block = items[offset:offset+size]
            swap = block[0]["swapped"]
            assert type(swap) is int and swap in (0, 1)
            swaps += swap
            first_side = block[0]["annotated"]
            assert first_side in (0, 1)
            votes = (block[0]["consensus"], block[1]["consensus"])
            for j, r in enumerate(block):
                assert set(r) == fields | {"preview", "primary"}
                assert all(type(r[k]) is int for k in fields)
                display, step = divmod(j, size//2)
                assert (r["group"], r["display"], r["iteration"]) == (group, display, step)
                assert r["swapped"] == swap
                # Cue and polarity select the target. Flipping the display
                # changes its side but preserves that target's vote count.
                target = (step//2) ^ (step%2)
                assert r["annotated"] == (first_side ^ display ^ target)
                assert r["consensus"] == votes[target] and r["minimum"] == min(votes)
                assert r["preview"] == block[j ^ 1]["preview"]
                assert type(r["preview"]) is list and len(r["preview"]) == 2
                assert all(type(x) in (int, float) for x in r["preview"])
                # The shared projection checks the preview decision, all six
                # physical vectors, votes, cap/tie marks and three duplicates.
                y, flags = projection(r)
                yield Row(tag, pair, int(r["slot"] != r["annotated"]), y, flags)
            offset += size
            group += 1
        assert swaps == n//2
    assert offset == 4220 and group == 693


def check_paths(v):
    assert v["X-101"] == v["Mask-101"] + v["X-Mask"] == v["Boost-101"] + v["X-Boost"]
    assert v["interaction"] == v["X-Boost"] - v["Mask-101"] == v["X-Mask"] - v["Boost-101"]


@lru_cache(maxsize=256)
def contrasts(y):
    assert len(y) == 8 and set(y) <= {0, 1}
    signed = {name: sum(y[i]*c for i, c in action) for name, action in ACTIONS.items()}
    check_paths(signed)
    return {(name, m): d*weight for m, weight in include(y).items() for name, d in signed.items()}


@lru_cache(maxsize=8192)
def limits(y, flags):
    """Jointly vary flagged calls before applying the shared eligibility mask."""
    observed = contrasts(y)
    support = [contrasts(a) for a in choices(y, flags)]
    return {key: (x, min(t[key] for t in support), max(t[key] for t in support))
            for key, x in observed.items()}


def panel(records):
    """Counts use observed eligibility. Ranges also admit newly eligible requests."""
    n, flags = Counter(), Counter()
    hits = {a: Counter() for a in ARMS}
    sums = {(name, m): Counter() for name in ACTIONS for m in MASKS}
    pairs = set()
    marked = errors = 0
    for r in records:
        pairs.add((r.tag, r.pair))
        scope = include(r.y)
        n.update(scope)
        marked += int(any(r.flags))
        errors += r.error
        for i, arm in enumerate(ARMS):
            flags[arm] += r.flags[i]
            hits[arm].update({m: take*r.y[i] for m, take in scope.items()})
            hits[arm]["lost"] += r.y[B]*(1-r.y[i])
            hits[arm]["forfeited"] += scope["gain"]*(1-r.y[i])
        for key, (obs, low, high) in limits(r.y, r.flags).items():
            c = sums[key]
            c["low"] += low
            c["high"] += high
            c["net"] += obs
            if scope[key[1]]:
                c[obs] += 1
    assert n["all"] == len(records) == n["errors"] + n["correct"]
    assert n["errors"] == n["gain"] + n["both_wrong"]
    for t in hits.values():
        assert t["errors"] == t["gain"] + t["both_wrong"]
        assert t["correct"] + t["lost"] == n["correct"]
        assert t["gain"] + t["forfeited"] == n["gain"]
        assert t["all"] == t["correct"] + t["errors"]
    assert hits["000"]["errors"] == hits["111"]["both_wrong"] == hits["111"]["forfeited"] == 0
    details = {}
    for name, action in ACTIONS.items():
        block = details[name] = {}
        for m in MASKS:
            c = sums[name, m]
            counts = [c[j] for j in range(-2, 3)]
            net = sum(j*v for j, v in enumerate(counts, -2))
            assert sum(counts) == n[m]
            assert net == c["net"] == sum(hits[ARMS[i]][m]*v for i, v in action)
            assert c["low"] <= net <= c["high"]
            if name != "interaction":
                assert counts[0] == counts[-1] == 0
            if name.endswith("-111") and m == "gain":
                assert net == -hits[name.removesuffix("-111")]["forfeited"] and c["high"] <= 0
            # For the interaction, wins and losses count positive and negative
            # requests. A contribution of magnitude two counts once here.
            block[m] = dict(net=net, low=c["low"], high=c["high"], counts=counts,
                            win=c[1]+c[2], loss=c[-1]+c[-2])
        assert block["all"]["net"] == block["correct"]["net"] + block["errors"]["net"]
        assert block["errors"]["net"] == block["gain"]["net"] + block["both_wrong"]["net"]
    for m in MASKS:
        check_paths({name: detail[m]["net"] for name, detail in details.items()})
    return dict(pairs=len(pairs), n=dict(n), hits={a: dict(v) for a, v in hits.items()},
                contrasts=details, flags=dict(flags), marked=marked, preview_errors=errors)


def family(records, evaluation):
    """Retain zero-contribution pairs in each of the three empirical strata."""
    totals = {tag: [Counter() for _ in range(SIZES[tag][0])] for tag in TAGS[1:]}
    for r in records:
        if r.tag == TAGS[0]:
            continue
        assert 0 <= r.pair < len(totals[r.tag])
        group = totals[r.tag][r.pair]
        group["requests"] += 1
        obs = contrasts(r.y)
        for key in TESTS:
            group[key] += obs[key]
    for tag, groups in totals.items():
        assert all(g["requests"] == SIZES[tag][1] for g in groups)
    out = {}
    for term, mask in TESTS:
        hist = [Counter(g[term, mask] for g in totals[t]) for t in TAGS[1:]]
        assert [sum(h.values()) for h in hist] == [157, 226, 174]
        grade = evaluation["contrasts"][term][mask]
        out[term+"."+mask] = mass_band(hist, grade, 300)
    assert len(out) == 15
    return out


def analyze(root=ROOT):
    if not __debug__:
        raise RuntimeError("enable assertions")
    records = list(rows(read(root)))
    panels = {t: panel([r for r in records if r.tag == t]) for t in TAGS}
    for label, tags in (("evaluation", TAGS[1:]), ("pool", TAGS)):
        p = panels[label] = panel([r for r in records if r.tag in tags])
        for key in ("pairs", "preview_errors", "marked"):
            assert p[key] == sum(panels[t][key] for t in tags)
        for m in MASKS:
            assert p["n"][m] == sum(panels[t]["n"][m] for t in tags)
            for term in ACTIONS:
                values = p["contrasts"][term][m]
                parts = [panels[t]["contrasts"][term][m] for t in tags]
                assert values["counts"] == [sum(x) for x in zip(*(v["counts"] for v in parts), strict=True)]
                for key in ("net", "low", "high", "win", "loss"):
                    assert values[key] == sum(v[key] for v in parts)
    assert panels["evaluation"]["pairs"] == 557 and panels["evaluation"]["n"]["all"] == 3132
    return dict(panels=panels, family=family(records, panels["evaluation"]))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    print(json.dumps(analyze(parser.parse_args().data), sort_keys=True, indent=2))
