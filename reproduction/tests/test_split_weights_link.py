"""Synthetic raw records for the paired multiplier links. No measurement files required."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from rerun import split_weights_link as link


def row(checker=link.new):
    pos = link.new.positions(792)
    pack = dict(full_len=792, start=15, end=int(pos[0,-1]), text_sha="e"*64, pos_sha=link.new.sha(pos))
    check = dict(cut=306, layers=28, seq=312, verified=56, hooks=56, steps=2,
                 active=[[t[0], 288-t[0]] for t in checker.ROWS])
    indices = [i-9 if i in (9,13,17) else i for i in range(18)]
    first = [f"{i:064x}" for i in indices]
    answers = [dict(tokens=[100+i, 99], gaps=[1., 2.], margin=1., generated=2,
                    pred="red" if i == 8 else "blue", capped=False) for i in indices]
    return dict(pack=pack, check=check, user=[7], suffix=6, answers=answers, first=first, anchors=first[:9:4])


def example(panel, swap):
    refs = [dict(uid=str(i), q="Color?", label=color, answers=[color]*10)
            for i, color in enumerate(("red", "blue"))]
    owners = {"familiar": (0, 1), "two": (1, 0), "single": (1,), "U": (1,)}[panel]
    for i in owners:
        refs[i]["query"] = ("dog", "cat")[i]
    positions = [2*i+n for i in owners for n in (0,1)]
    prompts = [link.new.request("photo", refs, k//2, k%2) for k in positions]
    inputs = dict(images=[dict(uid=r["uid"]) for r in refs], swap=swap, prompts=prompts)
    ref = dict(key=panel, ref=refs, panel=panel, index=0, votes=[10,10],
               slots=[[f ^ (k//2) ^ (k%2) for k in positions] for f in (0,1)])
    if panel in ("two", "U"):
        ref["positions"] = positions
    return (panel, inputs), ref


def block(pair, checker, scores=(2., 1.)):
    key, inputs = pair
    weights = [list(range(384)), [1.]*384]
    images = dict(weights=weights, visual=["a"*64,"b"*64], vision=[{}, {}])
    displays = []
    texts = inputs["prompts"]
    for flip in (0, 1):
        signals = [dict(term=link.new.digest(link.new.parse(t)[1]), visual=96, extra_text=8,
                        yes_no=[[v,0.] for v in scores], scores=list(scores),
                        rank=sorted((0,1), key=lambda j: -scores[j])) for t in texts[::2]]
        d, plan, _, _ = checker.expected(weights[::1-2*flip])
        batch = dict(swapped=inputs["swap"], plan=plan, details=dict(d, cache_bytes=2*28*18*306*2*512),
                     calls=1+2*len(texts), reader=1+2*len(texts), replays=[], full=0, stress=None,
                     rows=[row(checker) for _ in texts], prepare=1, elapsed=2,
                     memory=dict(allocated=1, reserved=2, free=8, total=10))
        displays.append(dict(flip=flip, signal=signals, passes=[batch]))
    return dict(key=key, images=images, displays=displays)


def spec(checker, treatment, proof, schedule):
    return dict(settings=[list(t) for t in checker.ROWS], treatment=treatment, inputs=proof, orders=schedule,
                blocks=693, requests=4220, panel="menu", exchange="dev", smoke=False, split="eval",
                model="7b", dataset="photo", backend="math", sites=384, width=288, cap=24,
                initial=True, reader_reduced=False, tf32=False, versions={}, revisions={}, origin="z",
                eos=[99], suffix={})


class SplitWeightsTimeouts(TestCase):
    def test_same_worker_limits_and_no_completed_stamp_on_timeout(self):
        import subprocess
        from tempfile import TemporaryDirectory
        from rerun import jobs
        for key, seconds in (("twsm7",598),("tweval7",7198)):
            with self.subTest(job=key), TemporaryDirectory() as directory:
                work = Path(directory)
                task = jobs.registry()[key]
                with (patch("rerun.jobs.check_inputs"), patch.dict(jobs.INDEX,clear=True),
                      patch("rerun.split_weights_prepare.prepare_split_weights"),
                      patch("rerun.split_weights_check.recover") as gate,
                      patch("rerun.jobs.checked") as seal,
                      patch("rerun.jobs.subprocess.run",side_effect=subprocess.TimeoutExpired(key,seconds)) as run):
                    with self.assertRaises(subprocess.TimeoutExpired):
                        jobs.execute([task],work)
                    self.assertEqual(run.call_count,1)
                    self.assertEqual(run.call_args.kwargs["timeout"],seconds)
                    self.assertEqual(run.call_args.args[0][3:],task.command())
                    if key=="tweval7":
                        gate.assert_called_once_with(work,"twsm7")
                    else:
                        gate.assert_not_called()
                    seal.assert_not_called()
                    self.assertFalse((work/("."+key+".json")).exists())


class SplitWeightsLink(TestCase):
    def test_both_roots_use_the_same_prompts_and_labels(self):
        work, prior = Path("new"), Path("previous")
        files, labels = {}, {}
        for stem, group, n in (("fill","fill",293), ("factor","text",226), ("hint","hint",174)):
            for kind in ("references", "requests"):
                for root in (work, prior):
                    files[root/f"{stem}-{kind}.json"] = stem.encode()
            labels[work/f"{stem}-references.json"] = dict(groups={group:[stem]*n})
        with patch.object(link.design, "panels", return_value=({"menu":[None]*693}, {})), \
             patch.object(link.new, "read", new=labels.__getitem__), \
             patch.object(Path, "read_bytes", new=lambda path: files[path]), \
             patch.object(Path, "is_file", new=lambda path: path in files):
            self.assertEqual(link.input_ids(work, prior)[2], ["fill"]*293 + ["factor"]*226 + ["hint"]*174)
            for file in ("factor-references.json", "hint-requests.json"):
                with patch.dict(files, {prior/file: b"mismatch"}), self.assertRaises(AssertionError):
                    link.input_ids(work, prior)

    def test_exhaustive_control_maps(self):
        for name, n, m in (("hard",14,6), ("matched",12,5)):
            common, chosen = link.controls(name)
            self.assertEqual(len(common), n)
            self.assertEqual(len(chosen), m)
            self.assertEqual(set(range(18))-set(common), {3,5,12,14} | ({10,16} if name == "matched" else set()))
            for slot in (0,1):
                selected = [link.design.selected(slot)[j] for j in chosen]
                self.assertTrue(set(selected) <= set(common))
                self.assertEqual(selected[0], 4)
                self.assertEqual(selected[-1], (8,0)[slot])
                self.assertFalse(set(selected) & {9,13,17})
        rows = tuple((k,h,s,288-s) for k,h,s,_ in link.design.ROWS)
        with patch.object(link.design, "ROWS", rows), patch.object(link.new, "ROWS", rows):
            with self.assertRaises(AssertionError):
                link.controls("hard")

    def test_same_physical_answers_different_selected_slots(self):
        for name in link.PRIOR:
            common, chosen = link.controls(name)
            a, b = row(), row()
            for r in (a, b):
                r["answers"][2]["gaps"][1] = 0.
            diff = Counter()
            link.add_request(diff, name, common, chosen, a, b, (0,1), 1, "red")
            self.assertEqual(diff["rows"], len(common))
            self.assertEqual(diff["selected_rows"], len(chosen))
            for key in ("grade", "pred", "tokens", "first_token", "first_logits", "new_misses", "flag"):
                self.assertEqual(diff[key], 0)
            for key in ("selected_grade", "selected_flag", "changed_selected", "changed_slot", "old_misses",
                        "changed_eligibility", "changed_shared_eligibility"):
                self.assertEqual(diff[key], 1)
            for key in ("selected_first_logits", "selected_tokens", "selected_first_token"):
                self.assertEqual(diff[key], len(chosen)-1)

    def test_exclusions_duplicates_and_shared_errors(self):
        a, b = row(), row()
        for i in (3,5,12,14,10,16,4,13):
            b["answers"][i]["pred"] = "red"
        for name, expected in (("hard",4), ("matched",2)):
            diff = Counter()
            link.add_request(diff, name, *link.controls(name), a, b, (1,1), 0, "red")
            self.assertEqual(diff["grade"], expected)
            self.assertEqual(diff["selected_grade"], expected//2)
            self.assertEqual(diff["changed_selected"], 1)
            self.assertEqual(diff["changed_eligibility"], 0)
            self.assertEqual(diff["changed_shared_eligibility"], 1)

    def test_flag_changes_distinguish_first_tie_later_tie_and_cap(self):
        a, b = row(), row()
        b["answers"][2].update(pred="The blue.", gaps=[1., 0.], tokens=[102, 73])
        d = link.differences(a, b, 2, 2, "blue")
        for key in ("flag", "tie", "gaps", "tokens", "pred"):
            self.assertEqual(d[key], 1)
        for key in ("first", "first_token", "margin", "first_logits", "grade", "normalized", "capped"):
            self.assertEqual(d[key], 0)
        a["answers"][2].update(margin=0., gaps=[0., 1.])
        b["answers"][2].update(gaps=[1.]*24, capped=True, generated=24, tokens=[7]*24)
        b["first"][2] = "f"*64
        d = link.differences(a, b, 2, 2, "blue")
        self.assertEqual(d["flag"], 0)
        for key in ("capped", "first", "first_token", "first_logits", "generated", "tie"):
            self.assertEqual(d[key], 1)

    def test_both_displays_tied_previews_and_invalid_metadata(self):
        pair, refs = example("two", True)
        a, b = block(pair, link.hard), block(pair, link.new, (1.,1.))
        def count():
            counter = Counter()
            link.add_block(counter, "hard", *link.controls("hard"), "two", pair, refs, a, b, [99])
            return counter
        diff = count()
        self.assertEqual(diff["previews"], 4)
        self.assertEqual(diff["changed_scores"], 4)
        self.assertEqual(diff["changed_slot"], 4)
        self.assertEqual(diff["selected_grade"], 4)
        self.assertEqual(diff["grade"], 0)
        self.assertEqual(diff["old_misses"], 4)
        for path, bad in ((("key",), "other"), (("images","visual",1), "c"*64),
                          (("displays",0,"passes",0,"swapped"), False),
                          (("displays",1,"passes",0,"details","suffix"), "x"*64),
                          (("displays",0,"passes",0,"rows",0,"user"), [8]),
                          (("displays",1,"signal",0,"scores"), [1.,2.])):
            with self.subTest(path=path):
                original = b
                b = deepcopy(original)
                target = b
                for k in path[:-1]:
                    target = target[k]
                target[path[-1]] = bad
                with self.assertRaises(AssertionError):
                    count()
                b = original

    def test_all_panels_and_separate_prior_root(self):
        # Use one intact pair per panel, testing both half orders and both cue owners.
        work, prior = Path("current"), Path("older")
        panels = [(panel,start,1) for panel,start,_ in link.PANELS]
        pairs, refs = zip(*(example("single", i%2 == 1) for i in range(693)))
        pairs, refs = list(pairs), list(refs)
        for panel, start, _ in panels:
            pairs[start], refs[start] = example(panel, start%2 == 1)
        schedule = link.design.digest(link.design.orders(pairs, "menu"))
        records = {}
        for root, checker, treatment in ((work,link.new,"split-weights"), (prior,link.hard,"hard-photo"),
                                          (prior,link.matched,"matched-suppression")):
            folder = root/checker.NAMES[1]
            records[folder/"spec.json"] = spec(checker, treatment, {}, schedule)
            for _, i, _ in panels:
                records[folder/f"{i:04d}.json"] = block(pairs[i], checker)
        with patch.object(link, "PANELS", panels), patch.object(link, "input_ids", return_value=(pairs,{},refs)), \
             patch.object(Path, "is_file", return_value=True), patch.object(link.new, "read", side_effect=records.__getitem__):
            summary = link.compare(work, prior)
            self.assertEqual(set(summary), {"hard","matched"})
            for name, n, m in (("hard",14,6), ("matched",12,5)):
                for panel, _, _ in panels:
                    diff = summary[name][panel]
                    size = 8 if panel in ("familiar", "two") else 4
                    self.assertEqual(diff["rows"], size*n)
                    self.assertEqual(diff["selected_rows"], size*m)
                    self.assertEqual(diff["layout_rows"], 2*n)
                    self.assertEqual(diff["changed_slot"], 0)
                    self.assertTrue(all(type(v) is int for v in diff.values()))
            records[work/"tweval7/spec.json"]["settings"][5][3] = 0
            with self.assertRaises(AssertionError):
                link.compare(work, prior)
