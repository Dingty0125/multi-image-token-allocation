"""Compare both orientations of Hard and Keep with the original native split reads.

Run after the two page checks with python -m rerun.hard_native_link --work WORK.
The native batch generated once per record. The new batch generated once per
distinct input, so the first call and the three additional calls are separated.
All grades use the references of the individual record. No predictions are exported.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np

from analysis import preview
from analysis.neutral_precision import exact
from . import hard_page_check as new
from .hard_page_link import pair_signal
from .score import digest, doc_choice, item, read
from hard_page_design import indices, layout
from mp_design import grade, lev
from native_pairs_design import COUNTS, RULES, masks, orientation


# Original prefix weights were one on every stored site. RULES supplies the
# suffix sums. Match the full triple before considering historical arm names.
NATIVE = tuple((COUNTS[i], COUNTS[i], s) for i, s, t in RULES)
assert all(s + t == 384 for i, s, t in RULES)
POLICIES = {"Keep": "H", "Hard": "E"}


def selected(slot):
    keep, hard = indices(slot)[2:4]
    return {"Keep": keep, "Hard": hard}


LINK = {j: NATIVE.index(new.ROWS[j]) for slot in (0, 1) for j in selected(slot).values()}
assert LINK == {1: 12, 7: 11, 10: 10, 16: 9}
assert all(LINK[j] == orientation(slot)[POLICIES[name]]
           for slot in (0, 1) for name, j in selected(slot).items())


def execution(a, b):
    assert a["rules"] == [list(r) for r in RULES] and a["counts"] == list(COUNTS)
    assert b["settings"] == [list(r) for r in new.ROWS] and b["treatment"] == "hard-page"
    assert a["backend"] == b["backend"] == "math" and a["max_answer"] == b["cap"] == 32
    assert a["primary"] == "3b" and a["questions"] == b["questions"] == 834
    assert a["model"] == b["model"] and a["versions"] == b["versions"]
    assert b["reader_reduced"] is b["tf32"] is False and b["initial"] is True
    assert "reader_reduced" not in a and "tf32" not in a
    assert a["sources"].items() <= b["sources"].items()
    return dict(
        model=a["model"], versions=a["versions"], backend=a["backend"], cap=b["cap"],
        weight_dtype="BF16", mask_dtype="FP32", preview="3b",
        native=dict(prefix_rows=len(COUNTS), suffix_rows=len(RULES), generations=a["questions"],
                    reader_reduced=None, tf32_check="disabled at startup"),
        current=dict(prefix_rows=len(new.ROWS), suffix_rows=len(new.ROWS), generations=b["distinct"],
                     reader_reduced=b["reader_reduced"], tf32_check="disabled at every reader call"),
        unavailable_native=["tokens", "gaps_after_first", "initial_logits", "reader_reduced",
                            "sparse_position_digest", "tags_digest", "prefix_digest", "suffix_digest"],
        scope="Native sparse positions, tags and biases are reconstructed from the archived plan. "
              "Only the full position digest was recorded. Native ties are identifiable for "
              "first-step ties and single-decision outputs. Caps also determine the combined flag.")


def native_columns(g, smol, k):
    """Reconstruct the original retained_bank.sources and offsets for a native rule."""
    row, left, right = RULES[k]
    sites = g["plan"]["rows"][row]
    size, width = (839, 405) if smol else (1554, 768)
    visual = (np.flatnonzero(np.asarray(g["metadata"]["vision"]["prefix"]) == 49190)
              if smol else np.r_[15:783, 785:1553])
    assert len(visual) == 2 * width
    tags = np.full(size, -1, dtype="<i8")
    tags[visual] = np.arange(2 * width)
    retain = tags < 0
    retain[visual[sites]] = True
    tags = tags[retain]
    assert tags[tags >= 0].tolist() == sites
    pos = new.positions(smol, size)[:, retain]
    suffix = np.zeros(len(tags), dtype="<f4")
    for side, total in ((tags < width, left), (tags >= width, right)):
        mask = side & (tags >= 0)
        count = int(mask.sum())
        if count:
            suffix[mask] = math.log(total / count) if total else -math.inf
        else:
            assert total == 0
    return sites, tags, pos, np.zeros_like(suffix), suffix


def pair_layout(g, h, smol):
    assert g["plan"] == masks(g["metadata"].get("weights"))
    # Rebuild the new grid independently of the historical plan and check its
    # packed hashes before comparing any individual sparse rows.
    weights = h["metadata"].get("weights")
    details, plan, positions, (pre, post) = new.expected(
        dict(metadata=h["metadata"], plan=masks(weights)), smol)
    assert details.items() <= h["bank"].items() and h["plan"] == plan
    grid = layout(weights)
    assert new.digest(grid) == plan
    width = 405 if smol else 768
    tags = np.full((18, details["cut"]), -1, dtype="<i8")
    if smol:
        visual = np.flatnonzero(np.asarray(h["metadata"]["vision"]["prefix"]) == 49190)
        # Count every intervening tile marker from the full original sequence.
        for j, sites in enumerate(grid):
            tags[j, np.arange(384) + visual[sites] - sites] = sites
    else:
        for j, sites in enumerate(grid):
            tags[j, np.arange(384) + 15 + 2 * (np.asarray(sites) >= width)] = sites
    assert new.sha(tags) == details["tags"]
    rows = {}
    for j, k in LINK.items():
        ids, old_tags, p, u, v = native_columns(g, smol, k)
        d = Counter(rows=1, changed_sites=int(ids != grid[j]))
        for name, x, y in (("tags", old_tags, tags[j]), ("position", p, positions[:, j]),
                           ("prefix", u, pre[j]), ("suffix", v, post[j])):
            d["changed_" + name] = int(x.tobytes() != y.tobytes())
        rows[j] = d
    return rows


def native_answer(a):
    assert set(a) == {"pred", "generated", "margin", "capped"}
    assert type(a["pred"]) is str and a["pred"].strip() == a["pred"]
    assert type(a["generated"]) is int and 1 <= a["generated"] <= 32
    assert type(a["capped"]) is bool and (not a["capped"] or a["generated"] == 32)
    assert type(a["margin"]) in (int, float) and math.isfinite(a["margin"]) and a["margin"] >= 0


def raw_delta(a, b):
    d = Counter(rows=1)
    for field in ("pred", "generated", "margin", "capped"):
        d[field] = int(a[field] != b[field])
    d["normalized"] = int(a["pred"].lower().strip() != b["pred"].lower().strip())
    d["first"] = int((a["margin"] == 0) != (b["margin"] == 0))
    return d


def pair_trace(a, b):
    native_answer(a)
    assert b["margin"] == b["gaps"][0] and len(b["gaps"]) == len(b["tokens"]) == b["generated"]
    d = raw_delta(a, b)
    for name, val in (("native", a), ("current", b)):
        d[name + "_first"] = int(val["margin"] == 0)
        d[name + "_cap"] = int(val["capped"])
        d[name + "_decisions"] = val["generated"]
    # First-step ties, one-decision stops and caps give some exact comparisons.
    # A positive initial margin alone does not rule out a later active tie.
    first = a["margin"] == 0
    known = first or a["generated"] == 1
    tie = 0 in b["gaps"]
    for name, available, old, current in (
            ("tie", known, first, tie),
            ("flag", known or a["capped"], first or a["capped"], tie or b["capped"])):
        d["current_" + name] = int(current)
        d["unknown_native_" + name] = int(not available)
        d["changed_known_" + name] = int(available and old != current)
    return d


def credit(a, labels):
    """Verify the inclusive and strict scores from the decoded text using fractions."""
    m = grade(a["pred"], labels)
    guess = a["pred"].lower().strip()
    keys = [s.lower().strip() for s in labels]
    assert keys and all(keys)
    raw = Fraction()
    if guess and guess != "none":
        raw = max(1 - Fraction(lev(s, guess), max(len(s), len(guess))) for s in keys)
    assert exact(m["raw"]) == raw
    assert exact(m["anls"]) == (raw if raw >= Fraction(1, 2) else 0)
    assert exact(m["strict_anls"]) == (raw if raw > Fraction(1, 2) else 0)
    assert m["correct"] == int(raw == 1)
    return dict(score=m["anls"], strict=m["strict_anls"], raw=m["raw"], exact=m["correct"],
                cap=int(a["capped"]), first=int(a["margin"] == 0), length=a["generated"])


def pair_grade(a, b, labels, earlier, current, j):
    k = LINK[j]
    before, now = credit(a, labels), credit(b, labels)
    assert all(before[f] == earlier[f][k] for f in ("score", "strict", "cap", "exact"))
    assert all(now[f] == current[f][j] for f in ("score", "exact", "cap", "first", "length"))
    assert current["tie"][j] == int(0 in b["gaps"])
    d = Counter(rows=1)
    for field in before:
        d[field] = int(before[field] != now[field])
    d["rational_anls"] = int(exact(before["score"]) != exact(now["score"]))
    return d, before, now


def counters():
    return dict(traces=Counter(), distinct_traces=Counter(), additional_traces=Counter(),
                native_repeat_vs_first=Counter(), grades=Counter(), layout=Counter())


def pair_prompt(old, now, smol):
    d = Counter(records=1)
    for field in ("user_sha", "words", "pack"):
        d["changed_" + field] = int(old[field] != now[field])
    for field in ("text_sha", "pos_sha", "full_len", "start", "end"):
        d["changed_" + field] = int(old["pack"][field] != now["pack"][field])
    full = new.positions(smol, old["pack"]["full_len"])
    assert new.sha(full) == old["pack"]["pos_sha"]
    cut, depth = (413, 24) if smol else (402, 28)
    suffix = old["pack"]["full_len"] - (839 if smol else 1554)
    assert suffix == old["words"] + 5
    d["changed_suffix"] = int(suffix != now["suffix"])
    assert len(old["main"]) == 13 and len(now["answers"]) == 18
    assert old["check"] == dict(
        active=[[k, 384-k] for k, _, _ in NATIVE], cut=cut, layers=depth,
        verified=depth*2, hooks=0, seq=cut+suffix, steps=max(v["generated"] for v in old["main"]))
    for field in ("cut", "layers", "seq", "verified", "hooks", "steps"):
        d["changed_" + field] = int(old["check"][field] != now["check"][field])
    return d


def add_record(targets, trace, grades, layout_delta, repeat):
    for dest in targets:
        dest["traces"].update(trace)
        dest["grades"].update(grades)
        dest["layout"].update(layout_delta)
        if repeat is None:
            dest["distinct_traces"].update(trace)
        else:
            dest["additional_traces"].update(trace)
            dest["native_repeat_vs_first"].update(repeat)


def levels(groups):
    """Selected estimates in percentage points. Each component has the same weight."""
    assert len(groups) == 173 and sum(map(len, groups.values())) == 834
    def mean(i, field):
        return 100 * sum(sum(exact(p[i][field]) for p in rows) / len(rows)
                         for rows in groups.values()) / len(groups)
    result = {}
    for field in ("score", "strict", "exact"):
        x, y = mean(0, field), mean(1, field)
        result[field] = dict(native=float(x), current=float(y), change=float(y - x))
    return result


def compare(root, key, prior=None):
    assert key in new.NAMES[2:]
    prior = root if prior is None else prior
    past = "mpp" + key[2:]
    a, b = read(prior / past / "spec.json"), read(root / key / "spec.json")
    assert past == b["source"] and b["origin"] == digest(prior / past / "spec.json")
    info = execution(a, b)
    new.checked(new.registry()[past], prior)
    old_rows = preview.load(preview.FILE.parent / "grids" / (past + ".json.gz"))["examples"]
    new_rows = new.recover(root, key)[0]["examples"]
    records = {}
    for x, y in zip(old_rows, new_rows, strict=True):
        assert all(x[k] == y[k] for k in new.FIELDS)
        records[y["display"], y["iteration"]] = x, y
    assert len(records) == len(new_rows) == 834
    refs = new.selection(read(root / "mp_data/index.json")["rows"], False, 0, 0)
    assert len(refs) == 173
    inputs, display_layout = Counter(), Counter()
    both, chosen = counters(), counters()
    per_row = {str(j): dict(native=LINK[j], triple=list(new.ROWS[j]), policy=name, slot=slot, **counters())
               for slot in (0, 1) for name, j in selected(slot).items()}
    policies = {name: counters() for name in POLICIES}
    points = {name: defaultdict(list) for name in POLICIES}
    smol = key.endswith("s")
    for i, block in enumerate(refs):
        sources = ((prior, past), (root, key), (prior, "mppeval3"), (root, "mppeval3"))
        data = [read(item(path, run, i)) for path, run in sources]
        assert all(r["key"] == block["key"] for r in data)
        for g, h, p, q, w in zip(*(r["galleries"] for r in data), block["galleries"], strict=True):
            assert g["pages"] == h["pages"] == p["pages"] == q["pages"] == w["pages"]
            inputs["changed_metadata"] += int(any(g["metadata"][k] != v for k, v in h["metadata"].items()))
            layout_delta = pair_layout(g, h, smol)
            for delta in layout_delta.values():
                display_layout.update(delta)
            assert g["kv"] * 18 == h["bank"]["cache_bytes"] * len(COUNTS)
            for name, size in (("native", g["kv"]), ("current", h["bank"]["cache_bytes"])):
                assert info[name].setdefault("prefix_cache_bytes", size) == size
            display = inputs["displays"]
            base = inputs["distinct"]
            for t, (old, left, right, ref) in enumerate(zip(
                    g["questions"], p["questions"], q["questions"], w["items"], strict=True)):
                x, y = records[display, t]
                ix = h["refs"][t]
                first = h["first"][ix]
                now = h["prompts"][ix]
                assert left["qid"] == old["qid"] == h["entries"][t] == ref["qid"]
                assert left["question_sha"] == old["question_sha"] == h["keys"][t] == ref["qsha"]
                inputs.update(pair_signal(left, right))
                slot = doc_choice(right)
                assert slot == x["slot"] == y["slot"] and ref["page"] == y["annotated"]
                assert base + ix == y["input_group"] and first <= t
                assert h["refs"][first] == ix
                inputs.update(pair_prompt(old, now, smol))
                inputs["misses"] += int(slot != ref["page"])
                inputs["distinct"] += int(t == first)
                inputs["additional"] += int(t != first)
                inputs["conflicting_labels"] += int(ref["page"] != w["items"][first]["page"])
                route = {j: name for name, j in selected(slot).items()}
                for j, k in LINK.items():
                    assert old["check"]["active"][k] == now["check"]["active"][j]
                    u, v = old["main"][k], now["answers"][j]
                    trace = pair_trace(u, v)
                    grades, before, after = pair_grade(u, v, ref["labels"], x, y, j)
                    targets = [both, per_row[str(j)]]
                    if j in route:
                        name = route[j]
                        targets.extend((chosen, policies[name]))
                        points[name][y["group"]].append((before, after))
                    repeat = None if first == t else raw_delta(g["questions"][first]["main"][k], u)
                    add_record(targets, trace, grades, layout_delta[j], repeat)
            inputs["displays"] += 1
    assert inputs["previews"] == inputs["records"] == 834 and inputs["misses"] == 126
    assert inputs["distinct"] == 831 and inputs["displays"] == 184
    assert inputs["additional"] == inputs["conflicting_labels"] == 3
    assert display_layout["rows"] == 184 * 4
    for group, n in [(both, 4), (chosen, 2)] + [(r, 1) for r in (*per_row.values(), *policies.values())]:
        assert group["traces"]["rows"] == group["grades"]["rows"] == group["layout"]["rows"] == 834 * n
        assert group["distinct_traces"]["rows"] == 831 * n
        assert group["additional_traces"]["rows"] == group["native_repeat_vs_first"]["rows"] == 3 * n
    for name in policies:
        policies[name]["points"] = levels(points[name])
    return dict(execution=info, inputs=inputs, layout=display_layout, both=both, selected=chosen,
                by_row=per_row, selected_by_policy=policies)


def link(root, prior=None):
    return {key: compare(root, key, prior) for key in new.NAMES[2:]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--require-identical", action="store_true")
    args = parser.parse_args()
    result = link(args.work, args.prior)
    if args.require_identical:
        assert result == read(new.EXPORT / "native_links.json")
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
