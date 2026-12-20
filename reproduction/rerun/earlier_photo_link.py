"""Compare Appendix E's direct Hard to the later split Hard, using existing grade exports.

Read the two private runs and emit aggregate counts only. The development check
uses the first phdev7 pair and the two primary displays in hfsm7, without grades.
"""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

import numpy as np

from . import hard_photo_check as new
from hard_photo_design import ROWS, layout, orders, panels, prompts, selected
from photo_match_design import preview_masks
from polar_design3 import clean, code, inventory, parse, plans, quota, request
from route import from_clause


DATA = Path(__file__).resolve().parents[1] / "data"
HARD = tuple(selected(slot)[3] for slot in (0, 1))
assert HARD == (16, 10) and tuple(ROWS[j] for j in HARD) == ((288,)*3, (0,)*3)
COMMON = ("pred", "generated", "capped", "margin")


def cohort(root, prior, development):
    """Recover the direct-run identities before consulting predictions."""
    old = "phdev7" if development else "pheval7"
    current = "hfsm7" if development else "hfeval7"
    panel = "dev" if development else "menu"
    split = "dev" if development else "eval"
    original = new.read(prior / old / "spec.json")
    spec = new.read(root / current / "spec.json")
    groups, proof = panels(root)
    pairs, stats, inputs = inventory(prior, "photo", split)
    assert original["index"] == inputs == proof["inputs"] and original["stats"] == stats
    assert original["source"] == spec["dataset"] == "photo"
    assert original["split"] == spec["split"] == split
    assert original["model"] == spec["model"] == "7b"
    assert original["versions"] == spec["versions"] and original["revisions"] == spec["revisions"]
    assert original["sources"].items() <= spec["sources"].items()
    assert spec["origin"] == new.file_digest(prior / "pheval7/spec.json")
    assert original["policy"] == dict(positions=384, preview=48, early=288, split=144, max_answer=24)
    assert original["blocks"] == len(pairs) == (16 if development else 136)
    assert not original["smoke"] and original["limit"] == original["offset"] == 0
    assert spec["inputs"] == proof and spec["panel"] == panel and spec["smoke"] is development
    assert spec["treatment"] == "hard-photo" and spec["settings"] == list(map(list, ROWS))
    assert spec["cap"] == 24 and spec["width"] == 288 and spec["sites"] == 384
    assert spec["backend"] == "math" and spec["initial"] and not spec["reader_reduced"] and not spec["tf32"]
    assert spec["orders"] == new.digest(orders(groups[panel], panel))
    assert spec["blocks"] == len(groups[panel]) and spec["requests"] == (8 if development else 4220)
    assert all(new.item(root, current, i).is_file() and new.item(root, current, i).with_suffix(".log").is_file()
               for i in range(spec["blocks"])), "incomplete split run"

    historical = pairs[:1] if development else pairs
    shared = groups[panel][:len(historical)]
    for (uid, pair), (key, inputs) in zip(historical, shared, strict=True):
        assert key == code("complete-eight", "dev" if development else "familiar", uid)
        assert inputs["images"] == [{k: photo[k] for k in ("uid", "file", "digest")} for photo in pair]
        assert prompts(inputs) == [request("photo", pair, j//2, j%2) for j in range(4)]
    # panels() checks disjoint image IDs and digests across all four panels.
    return old, current, spec["eos"], historical, shared


def exports(ordinary, hard):
    past, fresh = [json.loads(gzip.decompress(Path(path).read_bytes())) for path in (ordinary, hard)]
    assert past["name"] == "mheval7" and past["groups"] == 136 and len(past["examples"]) == 1088
    assert fresh["name"] == "hfeval7" and fresh["panel"] == "menu" and fresh["blocks"] == 693
    assert len(fresh["examples"]) == 4220
    return past["examples"], fresh["examples"][:1088]


def grades(records, indices, flip, j, slots, scores, swap, left, right):
    """Read the archived grades. quota8 follows the historical selector, quota0 opposes it."""
    rows = [table[8*i + 4*flip + j] for table, i in zip(records, indices, strict=True)]
    for r, i, slot in zip(rows, indices, slots, strict=True):
        assert (r["group"], r["display"], r["iteration"]) == (i, flip, j)
        assert r["slot"] == slot and r["annotated"] == (flip ^ (j//2) ^ (j%2))
    assert rows[1]["preview"] == scores and rows[1]["swapped"] == int(swap)
    old = rows[0]["scores"]
    assert old["hard"] == old["quota8"]
    modern = rows[1]["primary"]
    result = [[], []]
    for side, idx in enumerate(HARD):
        direct = old["quota8" if side == slots[0] else "quota0"]
        assert direct[2] == int(left[side]["capped"])
        r = right[side]
        assert modern["length"][idx] == r["generated"] and modern["cap"][idx] == int(r["capped"])
        assert modern["first"][idx] == int(r["margin"] == 0)
        assert modern["tie"][idx] == int(0 in r["gaps"])
        result[0].append(direct[0])
        result[1].append(modern["score"][idx])
    assert all(type(v) is int and v in (0, 1) for pair in result for v in pair)
    return result


def differences(a, b, hits=None):
    """The old margin is the first top-two logit gap, not a trajectory."""
    assert set(a) == set(COMMON)
    assert type(a["pred"]) is str and type(a["capped"]) is bool
    assert type(a["generated"]) is int and 1 <= a["generated"] <= 24
    assert not a["capped"] or a["generated"] == 24
    assert math.isfinite(a["margin"]) and a["margin"] >= 0
    d = Counter(rows=1)
    for field in COMMON:
        d["changed_"+field] += int(a[field] != b[field])
    p, q = a["margin"] == 0, b["margin"] == 0
    d.update(old_first=int(p), new_first=int(q), changed_first=int(p != q),
             old_cap=int(a["capped"]), new_cap=int(b["capped"]),
             changed_first_or_cap=int((p or a["capped"]) != (q or b["capped"])),
             old_decisions=a["generated"], new_decisions=b["generated"],
             changed_normalized=int(clean(a["pred"]) != clean(b["pred"])))
    if hits is not None:
        x, y = hits
        d.update(old_hits=x, new_hits=y, changed_grade=int(x != y),
                 lost=int(x > y), gained=int(x < y))
        assert d["changed_normalized"] or x == y, "identical normalized text with conflicting grades"
    return d


def add_request(report, left, right, slots, marks=None):
    # Physical rows compare the same side. Each selected policy uses its own preview.
    for name, u, v in (("first_image", 0, 0), ("second_image", 1, 1), ("selected", *slots),
                       ("opposite", 1-slots[0], 1-slots[1])):
        pair = None if marks is None else (marks[0][u], marks[1][v])
        delta = differences(left[u], right[v], pair)
        report[name].update(delta)
        if name in ("first_image", "second_image"):
            report["both"].update(delta)


def check_layout(old, current, batch, flip, inputs):
    step = 1 - 2*flip
    w = old["weights"][::step]
    prev = plans(24, w, old["div"][::step])
    grid = quota(w)
    assert prev["early"] == [grid[8], grid[0]]
    weights = current["weights"][::step]
    inputs["changed_preview_masks"] += int(prev["preview"] != preview_masks(weights))
    details, digest, pos, (before, after) = new.expected(weights)
    now = layout(weights)
    assert new.digest(now) == digest == batch["plan"]
    assert batch["details"] == dict(details, cache_bytes=2*28*18*306*2*512)
    # Direct One.sparse() retains all 18 nonvisual prefix positions, in order.
    visual = np.r_[15:399, 401:785]
    for side, idx in enumerate(HARD):
        ids = prev["early"][side]
        kept = np.sort(np.r_[0:15, 399, 400, 785, visual[ids]])
        assert len(kept) == 306 and all(i//384 == side for i in ids)
        assert not before[idx].any() and not after[idx].any()
        inputs["layouts"] += 1
        inputs["changed_sites"] += int(ids != now[idx])
        inputs["changed_positions"] += int(not np.array_equal(new.positions(786)[:, kept], pos[:, idx]))


def compare(work, prior=None, *, development=False, ordinary=DATA/"ordinary/mheval7.json.gz",
            hard=DATA/"hard_photo/hfeval7.json.gz"):
    if not __debug__:
        raise RuntimeError("enable assertions")
    root = Path(work)
    prior = Path(prior) if prior is not None else root
    old, current, eos, pairs, shared = cohort(root, prior, development)
    records = None if development else exports(ordinary, hard)
    # The historical anonymous export sorts the original keys, the new export uses manifest order.
    ordinal = {key: i for i, key in enumerate(sorted(uid for uid, _ in pairs))}
    report = {k: Counter() for k in ("inputs", "first_image", "second_image", "both", "selected", "opposite")}
    inputs = report["inputs"]
    for i, ((uid, pair), (key, entry)) in enumerate(zip(pairs, shared, strict=True)):
        a = new.read(new.item(prior, old, i))
        path = new.item(root, current, i)
        b = new.read(path)
        assert uid == a["key"] and key == b["key"] and a["hw"] == [16, 24]
        assert a["uids"] == [r["uid"] for r in pair]
        images = b["images"]
        assert len(a["value"]) == len(images["visual"]) == len(a["vision"]) == len(images["vision"]) == 2
        inputs["pairs"] += 1
        for side in (0, 1):
            inputs["images"] += 1
            inputs["changed_features"] += int(a["value"][side] != images["visual"][side])
            inputs["changed_weights"] += int(a["weights"][side] != images["weights"][side])
            inputs["changed_vision"] += int(not a["vision"][side].items() <= images["vision"][side].items())
        texts = prompts(entry)
        new.check_log(path, b, texts, entry["swap"], development)
        assert len(a["orders"]) == len(b["displays"]) == 2
        for flip, (display, current_display) in enumerate(zip(a["orders"], b["displays"], strict=True)):
            assert display["flip"] == current_display["flip"] == flip
            assert len(current_display["passes"]) == 1 + int(development)
            batch = current_display["passes"][0]
            assert batch["swapped"] is entry["swap"]
            assert len(batch["rows"]) == 4 + int(development) and len(display["prompts"]) == 4
            if development:
                assert batch["rows"] == current_display["passes"][1]["rows"]
            check_layout(a, images, batch, flip, inputs)
            inputs["displays"] += 1
            assert len(display["signals"]) == len(current_display["signal"]) == 2
            for j, text in enumerate(texts):
                x, y = display["prompts"][j], batch["rows"][j]
                new.verify_paths(y, eos)
                src, term, negative = parse(text)
                assert src == "photo" and x["name"] == term and x["neg"] == negative == j%2
                inputs["requests"] += 1
                inputs["changed_user"] += int(x["user"] != y["user"])
                inputs["changed_pack"] += int(not x["pack"].items() <= y["pack"].items())
                prev = display["signals"][term]
                p, q = prev["yn"], current_display["signal"][j//2]
                assert prev["name"] == term and new.digest(term) == q["term"]
                assert p.keys() == q.keys() - {"term"}
                if j%2 == 0:
                    inputs["previews"] += 1
                    inputs["changed_signal"] += int(any(p[k] != q[k] for k in p))
                    for field in p:
                        inputs["changed_"+field] += int(p[field] != q[field])
                slots = (from_clause(text, *new.check_signal(p)), new.direction(new.check_signal(q), negative))
                inputs["changed_slot"] += int(slots[0] != slots[1])
                left = [x["answers"]["early"+str(s)] for s in (0, 1)]
                right = [y["answers"][k] for k in HARD]
                marks = None
                if records is not None:
                    truth = flip ^ (j//2) ^ negative
                    inputs["old_misses"] += int(slots[0] != truth)
                    inputs["new_misses"] += int(slots[1] != truth)
                    marks = grades(records, (ordinal[uid], i), flip, j, slots, q["scores"], entry["swap"], left, right)
                add_request(report, left, right, slots, marks)
    n = 8 if development else 1088
    assert inputs["requests"] == n == 2*inputs["previews"] == 2*inputs["layouts"]
    assert report["both"]["rows"] == 2*n
    assert all(report[k]["rows"] == n for k in ("first_image", "second_image", "selected", "opposite"))
    return dict(direct=old, split=current, panel="dev" if development else "familiar", **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--ordinary", type=Path, default=DATA/"ordinary/mheval7.json.gz")
    parser.add_argument("--hard", type=Path, default=DATA/"hard_photo/hfeval7.json.gz")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2, sort_keys=True))
