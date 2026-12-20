"""Repeated errors and joint-task errors on matched photo targets.

The two 18-row layouts apply the same column numbers for these six grades.
Request slots are replayed from logits. Annotation IDs only check the pairing
and count preview mistakes. Uses only the Python standard library.
"""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
from itertools import product
import json
import math
from pathlib import Path
import sys

from paired_targets import (HEADER, analyze as reduce_pairs, check, completions,
                            drop_count, gain, score, terms)

ROOT = Path(__file__).resolve().parents[1] / "data"
PANELS = {"familiar": ("photo_match", "fmseen7", "familiar", 136, 4),
          "single": ("photo_match", "fmnew7", "single", 157, 2),
          "two": ("factor", "fxtext7", "text", 226, 4)}
COLUMNS = ((4, 8, 5, 7, 14, 16), (4, 0, 3, 1, 12, 10))
POLICIES = ("own", "first", "second", "either")
LAYOUTS = ("primary", "exchange")


def predicted(row):
    u, v = row["preview"]
    check(math.isfinite(u) and math.isfinite(v), "preview scores")
    # In display coordinates, choose the first slot at ties.
    return int(v < u if row["iteration"] % 2 else v > u)


@lru_cache(maxsize=6)
def panel(tag, root=ROOT):
    folder, source, name, n, width = PANELS[tag]
    d = json.loads(gzip.decompress((root / folder / (source+".json.gz")).read_bytes()))
    check((d["name"], d["panel"], d["blocks"], d["exchange"]) ==
          (source, name, n, "all"), "study type")
    raw = d["examples"]
    check(len(raw) == n*2*width, "request count")
    for i, row in enumerate(raw):
        g, r = divmod(i, 2*width)
        display, j = divmod(r, width)
        check((row["group"], row["display"], row["iteration"]) == (g, display, j), "record order")
        check(row["annotated"] in (0, 1) and predicted(row) == row["slot"], "preview replay")
        check(row["preview"] == raw[i^1]["preview"], "one choice per cue and display")
        check(row["annotated"] ^ display ^ (j % 2) == raw[2*width*g]["annotated"] ^ (j//2),
              "cue owner changes")
        for layout in LAYOUTS:
            v = row[layout]
            for field in ("score", "tie", "cap"):
                seq = v[field]
                check(len(seq) == 18 and set(seq) <= {0, 1}, field)
                check(seq[:9:4] == seq[9::4], "diagonal copies")
    return raw


def record(row, layout, side):
    code = COLUMNS[side]
    v = row[layout]
    return tuple(v["score"][k] for k in code), tuple(v["tie"][k] | v["cap"][k] for k in code)


def indices(tag, order):
    _, _, _, n, width = PANELS[tag]
    check(order or width == 4, "a cue per photo is necessary")
    for g in range(n):
        left = g*2*width
        for j in range(width):
            if order:
                yield left+j, left+j+width
            else:
                i = left+2*j
                yield i, i^3  # within each display, 0 with 3 and 2 with 1


def route_options(a, b, policy):
    check(policy in POLICIES, "unknown route")
    if policy == "own":
        return [(predicted(a), predicted(b))]
    # Match physical image identities across display permutations.
    x, y = (predicted(row) ^ row["display"] for row in (a, b))
    choices = (x,) if policy == "first" else (y,) if policy == "second" else sorted({x, y})
    return [(side ^ a["display"], side ^ b["display"]) for side in choices]


def pairs(tag, order=False, layout="primary", policy="own", root=ROOT):
    raw = panel(tag, root)
    check(layout in LAYOUTS, "layout")
    for i, j in indices(tag, order):
        a, b = raw[i], raw[j]
        check(a["group"] == b["group"] and a["display"] ^ b["display"] == int(order), "pair ID")
        check(a["annotated"] ^ b["annotated"] == int(order), "same target")
        candidates = [(record(a, layout, l), record(b, layout, r))
                      for l, r in route_options(a, b, policy)]
        yield a["group"], candidates


def export(matched):
    dst = csv.writer(sys.stdout, lineterminator="\n")
    dst.writerow(HEADER)
    for i, (group, candidates) in enumerate(matched):
        check(len(candidates) == 1, "CSV needs a fixed policy")
        for letter, (y, free) in zip("AB", candidates[0], strict=True):
            dst.writerow([group, i, letter, *(str(t)+("*" if f else "") for t, f in zip(y, free))])


def preview_audit(tag, order, root):
    rows = panel(tag, root)
    seen = Counter()
    shared = Counter()
    correct = Counter()
    for i, j in indices(tag, order):
        a, b = rows[i], rows[j]
        seen.update((i, j))
        status = "".join(str(int(predicted(v) == v["annotated"])) for v in (a, b))
        correct[status] += 1
        if all(gain(record(v, "primary", predicted(v))[0]) for v in (a, b)):
            shared[status] += 1
    check(seen == Counter(range(len(rows))), "each request exactly once")
    return dict(choices=dict(correct), both_gain_choices=dict(shared))


def compare(tag, order=False, root=ROOT):
    preview = preview_audit(tag, order, root)
    values = {}
    for layout in LAYOUTS:
        bank = {}
        for policy in POLICIES:
            bank[policy] = reduce_pairs(pairs(tag, order, layout, policy, root))
        check(sum(preview["both_gain_choices"].values()) == bank["own"]["rows"]["repeated"]["G"],
              "aligned successes")
        for policy in ("first", "second"):
            for variant in ("fixed", "free"):
                for k, (a, b) in bank[policy][variant]["bounds"].items():
                    lower, upper = bank["either"][variant]["bounds"][k]
                    check(lower <= a <= b <= upper, "common policy outside envelope")
        values[layout] = bank
    check(values["primary"] == values["exchange"], "layout disagreement")
    return dict(previews=preview, layouts_agree=True, policies=values["primary"])

def cross_metrics(items):
    """One target over both wordings and display orders. Grade a call once."""
    wa, wb, da, db = items  # A+, A-, B+, B- in display order
    groups = {"W": ((wa, wb), (da, db)), "D": ((wa, da), (wb, db))}
    summary = {}
    for kind, comparisons in groups.items():
        raw = [terms(*c) for c in comparisons]
        summary[kind] = {label+"."+stat: sum(v[label][stat] for v in raw)
                         for label in ("repeated", "extra", "joint", "pooled_shared", "pooled_other_right")
                         for stat in ("G", "P", "Q", "X")}
    return {k: summary["D"][k]-v for k, v in summary["W"].items()}


def compare_matchings(tag, layout, policy, root):
    """Use a single configuration for all four versions in each difference."""
    raw = panel(tag, root)
    check(tag in ("two", "familiar") and policy in ("own", "either"), "matched question")
    by_pair = defaultdict(lambda: (Counter(), Counter()))
    point = Counter()
    regions = {name: Counter() for name in ("both", "word_only", "order_only", "neither")}
    covered = Counter()
    for start in range(0, len(raw), 8):
        for step in (0, 2):
            i = start + step
            cells = (i, i^3, i^4, i^7)
            covered.update(cells)
            rows = [raw[t] for t in cells]
            check(len({r["annotated"] ^ r["display"] for r in rows}) == 1, "quad target")
            check(len({r["group"] for r in rows}) == 1, "quad group")
            options = []
            # The two same-display choices can be selected independently.
            # Once selected they must also be used for the order comparison.
            for first, second in product(route_options(*rows[:2], policy),
                                         route_options(*rows[2:], policy)):
                records = [record(r, layout, a) for r, a in zip(rows, first+second, strict=True)]
                if policy == "own":
                    values = [y for y, f in records]
                    point.update(cross_metrics(values))
                    for j, item in enumerate(values):
                        if gain(item):
                            word, order = gain(values[j^1]), gain(values[j^2])
                            region = ("both" if order else "word_only") if word else (
                                      "order_only" if order else "neither")
                            regions[region].update(score(item))
                options.extend(cross_metrics(v) for v in product(*map(completions, records)))
            lower, upper = by_pair[rows[0]["group"]]
            for k in options[0]:
                vs = [v[k] for v in options]
                lower[k] += min(vs)
                upper[k] += max(vs)
    check(covered == Counter(range(len(raw))), "disjoint quadruples")
    out = {"free": {}, "drop": {}}
    for key in lower:
        spans = [(l[key], h[key]) for l, h in by_pair.values()]
        out["free"][key] = [sum(z) for z in zip(*spans)]
        out["drop"][key] = drop_count(spans)
    if policy == "own":
        for k, v in point.items():
            check(out["free"][k][0] <= v <= out["free"][k][1], k)
        out["observed"] = dict(point)
        out["original_gain_regions"] = {k: dict(v) for k, v in regions.items()}
    return out


def cross(tag, word, order, root):
    out = {}
    for policy in ("own", "either"):
        a, b = (compare_matchings(tag, layout, policy, root) for layout in LAYOUTS)
        check(a == b, "joint cross-layout check")
        out[policy] = a
    for key, value in out["own"]["observed"].items():
        name, stat = key.split(".")
        first, second = (z["policies"]["own"]["rows"] for z in (word, order))
        check(second[name][stat] - first[name][stat] == value, "linked contrast")
    return out


def analyze(root=ROOT):
    data = {}
    for key in PANELS:
        item = {"order": compare(key, True, root)}
        if key != "single":
            item["word"] = compare(key, False, root)
            item["cross"] = cross(key, item["word"], item["order"], root)
        data[key] = item
    return data


if __name__ == "__main__":
    print(json.dumps(analyze(), sort_keys=True, indent=2))
