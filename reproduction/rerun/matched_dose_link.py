"""Compare shared physical and preview-selected photo readings against the original ordinary-prefix batch."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import ordinary_suffix_check as prior, matched_dose_check as new
import ordinary_suffix_design
import matched_dose_design as design
from polar_design3 import clean

PANELS = (("familiar", 0, 136), ("single", 136, 157), ("two", 293, 226), ("U", 519, 174))
PRIOR = {"ordinary": (prior, ordinary_suffix_design, "ordinary-suffix")}


def controls(name):
    """Verify both oriented selections and every shared physical slot."""
    old, previous, _ = PRIOR[name]
    assert old.ROWS == previous.ROWS and new.ROWS == design.ROWS
    extended = previous.ROWS
    common = tuple(i for i, (a, b) in enumerate(zip(extended, design.ROWS, strict=True)) if a == b)
    assert common == (0,1,7,8,9,10,12,14,16,17)
    assert set(extended) & set(design.ROWS) == {design.ROWS[i] for i in common}
    chosen = ((6,0), (3,1), (1,2), (7,3))
    for slot, expected in enumerate(((8,16,14,7,5,6,13,15), (0,10,12,1,3,2,4,11))):
        assert design.selected(slot) == expected
        prior = previous.selected(slot)
        assert all(prior[a] == expected[b] for a,b in chosen)
        assert {prior[a] for a,b in chosen} == set(prior) & set(expected) & set(common)
        assert {b for _,b in chosen} == {j for j,i in enumerate(expected) if i in common}
    for order in (list(range(18)), list(range(9,18)) + list(range(9))):
        for pre in (False, True):
            before, after = previous.recipe(order, pre), design.recipe(order, pre)
            for pos, i in enumerate(order):
                _, h, s, t = design.ROWS[i]
                assert after[pos] == ((pos, h, 288-h) if pre else (pos, s, t))
                if i in common:
                    assert before[pos] == after[pos]
    return common, chosen


def input_ids(work, prior):
    groups, proof = design.panels(work)
    refs = []
    for stem, panel, count in (("fill", "fill", 293), ("factor", "text", 226), ("hint", "hint", 174)):
        requests = stem+"-requests.json"
        labels = stem+"-references.json"
        assert (work/requests).read_bytes() == (prior/requests).read_bytes()
        if (prior/labels).is_file():
            assert (work/labels).read_bytes() == (prior/labels).read_bytes()
        records = new.read(work/labels)["groups"][panel]
        assert len(records) == count
        refs.extend(records)
    assert len(refs) == len(groups["menu"]) == 693
    return groups["menu"], proof, refs


def check_specs(before, after, name, proof, schedule):
    old, _, treatment = PRIOR[name]
    for spec, rows, rule in ((before, old.ROWS, treatment), (after, new.ROWS, "matched-dose")):
        assert spec["settings"] == [list(t) for t in rows] and spec["treatment"] == rule
        assert spec["inputs"] == proof and spec["orders"] == schedule
        assert spec["blocks"] == 693 and spec["requests"] == 4220 and spec["panel"] == "menu"
        assert spec["exchange"] == "dev" and not spec["smoke"] and spec["split"] == "eval"
        assert spec["model"] == "7b" and spec["dataset"] == "photo" and spec["backend"] == "math"
        assert spec["sites"] == 384 and spec["width"] == 288 and spec["cap"] == design.LIMIT
        assert spec["initial"] and not spec["reader_reduced"] and not spec["tf32"]
    for key in ("versions", "revisions", "origin", "eos", "suffix"):
        assert before[key] == after[key]
    assert after["eos"] and after["eos"] == sorted(set(after["eos"]))


def check_layout(old, left, right, weights, swap, eos, width, common):
    """The worker restores canonical row order before exporting either half layout."""
    a, b = old.expected(weights), new.expected(weights)
    for checker, batch, grid in ((old, left, a), (new, right, b)):
        checker.check_pass(batch, eos, development=False, first=True, swapped=swap,
                           expected_grid=grid, width=width)
    # Reconstructed rotary positions and both sets of additive attention offsets.
    _, _, positions_a, offsets_a = a
    _, _, positions_b, offsets_b = b
    assert np.array_equal(positions_a[:, common], positions_b[:, common])
    for x, y in zip(offsets_a, offsets_b, strict=True):
        assert np.array_equal(x.take(common, axis=0), y.take(common, axis=0))


def differences(left, right, i, k, label):
    a, b = left["answers"][i], right["answers"][k]
    delta = {key: int(a[key] != b[key]) for key in ("pred", "tokens", "gaps", "margin", "generated", "capped")}
    x, y = clean(a["pred"]), clean(b["pred"])
    tie_a, tie_b = 0 in a["gaps"], 0 in b["gaps"]
    delta.update(first_logits=int(left["first"][i] != right["first"][k]),
                 first_token=int(a["tokens"][0] != b["tokens"][0]),
                 first=int((a["margin"] == 0) != (b["margin"] == 0)),
                 tie=int(tie_a != tie_b), flag=int((tie_a or a["capped"]) != (tie_b or b["capped"])),
                 normalized=int(x != y), grade=int((x == label) != (y == label)))
    return delta


def add_request(diff, name, common, chosen, left, right, slots, actual, label):
    for key in ("pack", "suffix", "user"):
        assert left[key] == right[key]
    diff.update(requests=1, changed_slot=int(slots[0] != slots[1]),
                old_misses=int(slots[0] != actual), new_misses=int(slots[1] != actual))
    for i in common:
        diff.update(differences(left, right, i, i, label))
        diff["rows"] += 1

    # Compare the same named policies even if their physical targets changed.
    prev = PRIOR[name][1].selected(slots[0])
    now = design.selected(slots[1])
    changed = False
    for old_j, new_j in chosen:
        i, k = prev[old_j], now[new_j]
        assert i in common and k in common
        delta = differences(left, right, i, k, label)
        diff.update({"selected_"+key: value for key, value in delta.items()})
        diff["selected_rows"] += 1
        changed |= bool(delta["grade"])
    diff["changed_selected"] += int(changed)
    eligibility = []
    for row, indices, roles in ((left, prev, (6,3)), (right, now, (0,1))):
        base, full = (clean(row["answers"][indices[j]]["pred"]) == label for j in roles)
        eligibility.append((not base, not base and full))
    diff["changed_E"] += int(eligibility[0][1] != eligibility[1][1])
    diff["changed_eligibility"] += int(eligibility[0][0] != eligibility[1][0])
    diff["old_E"] += int(eligibility[0][1])
    diff["new_E"] += int(eligibility[1][1])


def add_block(diff, name, common, chosen, panel, pair, ref, a, b, eos):
    old = PRIOR[name][0]
    key, inputs = pair
    texts = design.prompts(inputs)
    assert key == a["key"] == b["key"] == ref["key"]
    assert [r["uid"] for r in ref["ref"]] == [r["uid"] for r in inputs["images"]]
    assert len(ref["ref"]) == len(ref["slots"]) == 2 and all(len(s) == len(texts) for s in ref["slots"])
    for r, votes in zip(ref["ref"], ref["votes"], strict=True):
        assert len(r["answers"]) == 10 and votes >= 5
        label = clean(r["label"])
        assert label and sum(clean(answer) == label for answer in r["answers"]) == votes
    assert a["images"] == b["images"] and len(a["images"]["vision"]) == len(a["images"]["visual"]) == 2
    assert len(a["displays"]) == len(b["displays"]) == 2
    diff["images"] += 2
    for flip, (x, y) in enumerate(zip(a["displays"], b["displays"], strict=True)):
        assert x["flip"] == y["flip"] == flip and len(x["passes"]) == len(y["passes"]) == 1
        assert len(x["signal"]) == len(y["signal"]) == len(texts)//2
        ba, bb = x["passes"][0], y["passes"][0]
        weights = a["images"]["weights"][::1-2*flip]
        check_layout(old, ba, bb, weights, inputs["swap"], eos, len(texts), common)
        diff.update(displays=1, layout_rows=len(common))
        for cue, (p, q) in enumerate(zip(x["signal"], y["signal"], strict=True)):
            assert p["extra_text"] == q["extra_text"]
            scores = old.check_signal(p), new.check_signal(q)
            diff.update(previews=1, changed_signal=int(p != q), changed_scores=int(scores[0] != scores[1]))
            for negative in (0, 1):
                j = 2*cue + negative
                text = texts[j]
                src, term, bit = new.parse(text)
                assert (src, bit) == ("photo", negative) and p["term"] == q["term"] == design.digest(term)
                slots = old.direction(scores[0], negative), new.direction(scores[1], negative)
                actual = (new.text_side if panel == "two" else new.cue_side)(text, ref, j, flip)
                label = clean(ref["ref"][actual ^ flip]["label"])
                assert label
                add_request(diff, name, common, chosen, ba["rows"][j], bb["rows"][j], slots, actual, label)


def compare(work, original=None):
    if not __debug__:
        raise RuntimeError("enable assertions")
    work = Path(work)
    prior = work if original is None else Path(original)
    current = work/new.NAMES[1]
    previous = {name: prior/old.NAMES[1] for name, (old, _, _) in PRIOR.items()}
    for folder in (current, *previous.values()):
        assert all((folder/f"{i:04d}.json").is_file() for i in range(693))
    pairs, proof, refs = input_ids(work, prior)
    schedule = design.digest(design.orders(pairs, "menu"))
    after = new.read(current/"spec.json")
    mappings = {name: controls(name) for name in previous}
    for name, folder in previous.items():
        check_specs(new.read(folder/"spec.json"), after, name, proof, schedule)
    summary = {name: {} for name in previous}
    for panel, start, n in PANELS:
        counts = {name: Counter() for name in previous}
        for i in range(start, start+n):
            if panel in ("familiar", "single"):
                assert (refs[i]["panel"], refs[i]["index"]) == (panel, i-start)
            path = f"{i:04d}.json"
            b = new.read(current/path)
            for name, folder in previous.items():
                add_block(counts[name], name, *mappings[name], panel, pairs[i], refs[i],
                          new.read(folder/path), b, after["eos"])
        for name, diff in counts.items():
            common, chosen = mappings[name]
            assert diff["displays"] == diff["images"] == 2*n
            assert diff["layout_rows"] == 2*n*len(common)
            assert diff["requests"] == 2*diff["previews"] == n*(8 if panel in ("familiar", "two") else 4)
            assert diff["rows"] == len(common)*diff["requests"]
            assert diff["selected_rows"] == len(chosen)*diff["requests"]
            summary[name][panel] = dict(diff)
    combined = Counter()
    for panel in summary["ordinary"].values():
        combined.update(panel)
    assert combined["rows"] == 42200 and combined["selected_rows"] == 16880
    totals = {"requests","old_misses","new_misses","rows","selected_rows","old_E","new_E",
              "images","displays","layout_rows","previews"}
    uncoupled = {k:v for k,v in combined.items() if k not in totals and v}
    summary["cross_run"] = dict(totals={k:combined[k] for k in sorted(totals)},
                                disagreements=uncoupled, equivalent=not bool(uncoupled))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("original", nargs="?", type=Path)
    from .matched_dose_evidence import require
    args=parser.parse_args()
    require(args.work,"dseval7")
    print(json.dumps(compare(**vars(args)),sort_keys=True,indent=2))
