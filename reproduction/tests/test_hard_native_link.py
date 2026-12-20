"""Offline checks with synthetic questions, rankings and answers only."""
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from rerun import hard_native_link as link


def native(pred="a", steps=2, margin=0.5, cap=False):
    return dict(pred=pred, generated=steps, margin=margin, capped=cap)


def current(pred="a", gaps=(0.5, 0.5), cap=False):
    return dict(native(pred, len(gaps), gaps[0], cap), gaps=list(gaps), tokens=list(range(len(gaps))))


def gallery(smol):
    if smol:
        prefix = [0]*5 + ([49190]*81 + [1, 2])*10 + [3]*4
        meta = dict(vision=dict(prefix=prefix))
    else:
        meta = dict(weights=[list(range(768)), [7]*768])
    g = dict(metadata=meta, plan=link.masks(meta.get("weights")))
    bank, plan, _, _ = link.new.expected(g, smol)
    return g, dict(metadata=meta, plan=plan, bank=bank)


class HardNativeLink(unittest.TestCase):
    def test_both_orientations(self):
        self.assertEqual(link.LINK, {1: 12, 7: 11, 10: 10, 16: 9})
        self.assertEqual(link.selected(0), {"Keep": 7, "Hard": 16})
        self.assertEqual(link.selected(1), {"Keep": 1, "Hard": 10})
        for j, triple in {1: (192, 192, 0), 7: (192, 192, 384),
                          10: (0, 0, 0), 16: (384, 384, 384)}.items():
            self.assertEqual(link.NATIVE[link.LINK[j]], triple)
            self.assertEqual(link.new.ROWS[j], triple)
        for bad in (-1, 2, True, 0.0):
            with self.assertRaises(ValueError):
                link.selected(bad)

    def test_layout_keeps_markers_and_empty_spans(self):
        for smol in (True, False):
            g, h = gallery(smol)
            delta = link.pair_layout(g, h, smol)
            self.assertEqual(set(delta), set(link.LINK))
            for j, k in link.LINK.items():
                sites, tags, pos, pre, post = link.native_columns(g, smol, k)
                self.assertEqual(delta[j], Counter(rows=1))
                self.assertEqual(np.count_nonzero(tags < 0), 29 if smol else 18)
                self.assertEqual(tags[tags >= 0].tolist(), sites)
                self.assertEqual(pos.shape, (3, len(tags)))
                self.assertFalse(pre.any())
                self.assertFalse(post[tags < 0].any())
                if j in (10, 16):
                    self.assertFalse(post.any())
                    self.assertTrue(all((s < (405 if smol else 768)) == (j == 16) for s in sites))
                else:
                    on = (tags < (405 if smol else 768)) == (j == 7)
                    self.assertTrue(np.isneginf(post[(tags >= 0) & ~on]).all())
                    self.assertTrue(np.all(post[(tags >= 0) & on] == np.float32(np.log(2))))
            for field in ("position", "tags", "prefix", "suffix"):
                with self.assertRaises(AssertionError):
                    link.pair_layout(g, dict(h, bank=dict(h["bank"], **{field: "bad"})), smol)

    def test_independent_layout_reconstruction(self):
        g, h = gallery(False)
        changed = [g["metadata"]["weights"][0][::-1], [7]*768]
        old = dict(metadata=dict(weights=changed), plan=link.masks(changed))
        d = link.pair_layout(old, h, False)
        for field in ("changed_sites", "changed_position", "changed_tags"):
            self.assertEqual({j for j in d if d[j][field]}, {1, 7, 16})
        with self.assertRaises(AssertionError):
            link.pair_layout(dict(g, plan=old["plan"]), h, False)

    def test_flag_availability(self):
        # A later tie is only observable in the new data. Never count an unknown
        # native tie as agreement or as a change in the combined flag.
        d = link.pair_trace(native(), current(gaps=(0.5, 0.0)))
        self.assertEqual(d["current_tie"], 1)
        self.assertEqual(d["unknown_native_tie"], 1)
        self.assertEqual(d["unknown_native_flag"], 1)
        self.assertEqual(d["changed_known_flag"], 0)
        self.assertNotIn("tokens", d)
        self.assertNotIn("gaps", d)
        for a in (native(margin=0), native(steps=32, cap=True)):
            d = link.pair_trace(a, current())
            self.assertEqual(d["unknown_native_flag"], 0)
            self.assertEqual(d["changed_known_flag"], 1)
            self.assertEqual(d["unknown_native_tie"], int(a["capped"]))
            self.assertEqual(d["first"], int(not a["capped"]))
        d = link.pair_trace(native("", steps=1), current("", gaps=(0.0,)))
        self.assertEqual(d["changed_known_tie"], 1)
        for bad in (native(steps=0), native(cap=True), native(margin=float("nan"))):
            with self.assertRaises(AssertionError):
                link.pair_trace(bad, current())
        with self.assertRaises(KeyError):
            link.pair_trace(native(), native())

    def test_reference_specific_scores_and_no_fallback(self):
        a, b = native("Ab"), current("ac")
        for j, k in link.LINK.items():
            for labels in (["ab"], ["AC"]):
                old = link.credit(a, labels)
                earlier = {f: [None]*13 for f in old}
                for f, value in old.items():
                    earlier[f][k] = value
                now = link.new.marks([b]*18, {"labels": labels})
                delta, x, y = link.pair_grade(a, b, labels, earlier, now, j)
                self.assertEqual(delta["score"], 1)
                self.assertEqual(delta["rational_anls"], 1)
                self.assertEqual(delta["exact"], 1)
                self.assertEqual((x["score"], y["score"]), (1, .5) if labels == ["ab"] else (.5, 1))
                self.assertEqual(y["strict"], int(labels == ["AC"]))
                now["score"][j] = earlier["score"][k]
                with self.assertRaises(AssertionError):
                    link.pair_grade(a, b, labels, earlier, now, j)
        for guess in ("", "NONE"):
            self.assertEqual(link.credit(native(guess), ["none"])["score"], 0)

    def test_repeated_calls_and_component_weights(self):
        # Three repeated requests have independent historical calls. Change only
        # those calls here. Every record gets its own grade on the shared answer.
        summary = link.counters()
        original, extra, now = native(), native("b", margin=0), current()
        groups = {j: [] for j in range(173)}
        for i in range(834):
            a = original if i < 831 else extra
            repeat = None if i < 831 else link.raw_delta(original, a)
            label = ["a"] if i < 831 else ["b"]
            x, y = link.credit(a, label), link.credit(now, label)
            parts = Counter(rows=1, score=int(x["score"] != y["score"]))
            link.add_record([summary], link.pair_trace(a, now), parts, Counter(rows=1), repeat)
            groups[min(i, 172)].append((x, y))
        self.assertEqual(summary["traces"]["rows"], 834)
        self.assertEqual(summary["distinct_traces"]["rows"], 831)
        self.assertEqual(summary["distinct_traces"]["pred"], 0)
        self.assertEqual(summary["additional_traces"]["pred"], 3)
        self.assertEqual(summary["native_repeat_vs_first"]["first"], 3)
        self.assertEqual(summary["grades"]["score"], 3)
        points = link.levels(groups)["score"]
        self.assertEqual(points["native"], 100.)
        self.assertAlmostEqual(points["change"], -100 * 3 / (662 * 173))

    def test_complete_panel_uses_preview_even_on_misses(self):
        # The only fresh change is on the first-page Hard row. Three additional
        # native calls change Keep on the preview-selected page. No files needed.
        root = Path("synthetic")
        key, past = "hpeval7", "mppeval7"
        common = dict(model="7b", versions={}, sources={}, backend="math", questions=834)
        old_spec = dict(common, rules=list(map(list, link.RULES)), counts=list(link.COUNTS),
                        primary="3b", max_answer=32)
        spec = dict(common, settings=list(map(list, link.new.ROWS)), treatment="hard-page",
                    cap=32, initial=True, tf32=False, reader_reduced=False, distinct=831,
                    source=past, origin="fixture")
        files = {root / past / "spec.json": old_spec, root / key / "spec.json": spec,
                 root / "mp_data/index.json": {"rows": []}}
        refs = [dict(key=i, galleries=[]) for i in range(173)]
        for name in (key, past, "mppeval3"):
            for i in range(173):
                files[link.item(root, name, i)] = dict(key=i, galleries=[])
        old_rows, new_rows = [], []
        pack = dict(full_len=1560, start=15, end=87, text_sha="text",
                    pos_sha=link.new.sha(link.new.positions(False, 1560)))
        check = dict(cut=402, layers=28, verified=56, hooks=0, steps=2, seq=408,
                     active=[[k, 384-k] for k, _, _ in link.NATIVE])
        updated = dict(check, hooks=56, active=[[k, 384-k] for k, _, _ in link.new.ROWS])
        prompt = dict(pack=pack, words=1, user_sha="prompt")
        fresh = [current("b" if j == 16 else "a") for j in range(18)]
        base = 0
        for display in range(184):
            group = min(display, 172)
            pages = [display, -display-1]
            slot = display % 2
            count = 4 + int(display < 95)
            ix = list(range(count)) + ([0] if display < 3 else [])
            g = dict(pages=pages, questions=[], kv=5)
            h = dict(pages=pages, refs=ix, first=list(range(count)), keys=ix, entries=list(range(len(ix))),
                     metadata={}, bank={"cache_bytes": 18},
                     prompts=[dict(prompt, check=updated, answers=fresh, suffix=6)]*count)
            p = dict(pages=pages, questions=[])
            for name, block in ((key, h), (past, g), ("mppeval3", p)):
                files[link.item(root, name, group)]["galleries"].append(block)
            items = []
            refs[group]["galleries"].append(dict(pages=pages, items=items))
            for j, ident in enumerate(ix):
                repeat = ident != j
                # The final 123 distinct questions and three repeated records
                # have an annotation opposite to the likelihood choice.
                page = slot ^ int(base + ident >= 708 or repeat)
                ref = dict(page=page, qid=j, qsha=ident, labels=["b" if repeat else "a"])
                items.append(ref)
                scores = [-1, -2] if not slot else [-2, -1]
                ll = dict(steps=1, rank=[slot, 1-slot], scores=scores, logp=[[v] for v in scores])
                p["questions"].append(dict(qid=j, question_sha=ident, signals={"ll": ll}))
                original = [native() for _ in range(13)]
                if repeat:
                    original[11 + slot] = native("b")
                g["questions"].append(dict(prompt, qid=j, question_sha=ident, main=original, check=check))
                fields = dict(display=display, group=group, iteration=j, slot=slot,
                              annotated=page, input_group=base+ident)
                hits = [int(a["pred"] in ref["labels"]) for a in original]
                old_rows.append(dict(fields, score=hits, strict=hits, exact=hits, cap=[0]*13))
                new_rows.append(dict(fields, **link.new.marks(fresh, ref)))
            base += count
        layouts = {j: Counter(rows=1) for j in link.LINK}
        with (patch.object(link, "read", side_effect=files.__getitem__),
              patch.object(link, "digest", return_value="fixture"),
              patch.object(link.new, "checked"),
              patch.object(link.preview, "load", return_value={"examples": old_rows}),
              patch.object(link.new, "recover", return_value=({"examples": new_rows}, [], [])),
              patch.object(link.new, "selection", return_value=refs),
              patch.object(link, "pair_layout", return_value=layouts)):
            out = link.compare(root, key)
        self.assertEqual(out["inputs"]["misses"], 126)
        self.assertIsNone(out["execution"]["native"]["reader_reduced"])
        self.assertEqual(out["layout"]["rows"], 736)
        self.assertEqual(out["both"]["traces"]["rows"], 3336)
        self.assertEqual(out["both"]["grades"]["score"], 837)
        self.assertEqual(out["selected"]["traces"]["rows"], 1668)
        hard, keep = (out["selected_by_policy"][name] for name in ("Hard", "Keep"))
        self.assertEqual(hard["distinct_traces"]["pred"], 416)
        self.assertEqual(hard["grades"]["score"], 418)
        self.assertEqual(keep["native_repeat_vs_first"]["pred"], 3)
        self.assertEqual(keep["grades"]["score"], 3)
        self.assertEqual(keep["distinct_traces"]["pred"], 0)


if __name__ == "__main__":
    unittest.main()
