"""Synthetic grades on the matched-s schedule. No new outcomes are required."""
from collections import Counter
from copy import deepcopy
import gzip
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from analysis import split_weights as sw

INDEX = ((4, 14, 7, 16, 15, 6, 8, 5), (4, 12, 1, 10, 11, 2, 0, 3))
TERMS = ("Mask-101", "X-Boost", "Boost-101", "X-Mask", "interaction")
SETS = ("all", "gain", "both_wrong")
ZERO = (0,)*8


def reference(y):
    b, mask, keep, hard, r, x, o, boost = y
    effects = (mask-r, x-boost, boost-r, x-mask, (x+r)-(boost+mask))
    assert effects[0]+effects[3] == effects[1]+effects[2] == x-r
    assert effects[1]-effects[0] == effects[3]-effects[2] == effects[-1]
    obs = dict(zip(TERMS, effects, strict=True))
    obs["X-101"] = x-r
    for arm, grade in zip(("000", "Mask", "Keep", "Hard", "101", "X", "Boost"),
                          (b, mask, keep, hard, r, x, boost), strict=True):
        obs[arm+"-111"] = grade-o
    eligible = dict(all=True, gain=b < o, both_wrong=b == o == 0, correct=b, errors=not b)
    return {(term, m): d if yes else 0 for term, d in obs.items() for m, yes in eligible.items()}


def put(r, y, flags=ZERO):
    p = r["primary"] = dict(score=[0]*18, votes=[0]*18, length=[2]*18,
                            cap=[0]*18, tie=[0]*18, first=[0]*18)
    for i, k in enumerate(INDEX[r["slot"]]):
        p["score"][k] = y[i]
        p["votes"][k] = r["consensus"]*y[i]
        p["tie"][k] = flags[i]
    for v in p.values():
        v[9::4] = v[:9:4]


def fixture():
    raw = json.loads(gzip.decompress((sw.ROOT/"matched_s/mseval7.json.gz").read_bytes()))
    raw["name"] = "tweval7"
    # Replace every physical response. Deliberately give calibration a large
    # effect and leave most evaluation pairs with zero contributions.
    pos = (0, 0, 0, 0, 1, 1, 1, 0)
    neg = (0, 1, 0, 0, 0, 0, 1, 1)
    for i, r in enumerate(raw["examples"]):
        if i <= 1088:
            put(r, pos)
        elif i == 1089:
            put(r, (0, 0, 0, 0, 0, 1, 1, 0))
        elif i == 1092:
            put(r, neg)
        elif i == 1716:
            put(r, (0, 0, 0, 0, 1, 1, 0, 0), (0, 0, 0, 0, 0, 0, 1, 0))
        elif i == 3524:
            put(r, (1, 0, 0, 1, 0, 1, 1, 0))
        else:
            put(r, ZERO)
    return raw


class CheckArithmetic(TestCase):
    def test_all_grades(self):
        self.assertEqual(sw.ARMS, ("000", "Mask", "Keep", "Hard", "101", "X", "111", "Boost"))
        self.assertEqual(set(sw.TESTS), set(product(TERMS, SETS)))
        for y in product((0, 1), repeat=8):
            self.assertEqual(sw.contrasts(y), reference(y))

    def test_all_joint_flag_states(self):
        # Fixed zero, fixed one or free for B, O and all four factorial arms.
        for state in product(range(3), repeat=6):
            b, m, r, x, o, p = state
            axes = (b, m, 1, 0, r, x, o, p)
            y = tuple(int(v != 0) for v in axes)
            flags = tuple(int(v == 2) for v in axes)
            possible = [reference(t) for t in product(*((0, 1) if v == 2 else (v,) for v in axes))]
            checked = sw.limits(y, flags)
            for k, net in reference(y).items():
                vs = [t[k] for t in possible]
                self.assertEqual(checked[k], (net, min(vs), max(vs)))
        free = sw.limits(ZERO, (1,)*8)
        self.assertEqual(free["interaction", "gain"], (0, -2, 2))
        self.assertEqual(free["Hard-111", "gain"], (0, -1, 0))
        self.assertEqual(free["Keep-111", "both_wrong"], (0, 0, 1))

    def test_shared_gate_and_signed_counts(self):
        # Both masking effects are +1 whenever this request qualifies.
        # Allowing the two effects different eligibility would widen the range.
        y = (0, 1, 0, 0, 0, 1, 1, 0)
        v = sw.limits(y, (1, 0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(v["Mask-101", "gain"], (1, 0, 1))
        self.assertEqual(v["X-Boost", "gain"], (1, 0, 1))
        self.assertEqual(v["interaction", "gain"], (0, 0, 0))
        examples = [(0, 0, 0, 0, 1, 1, 1, 0), (0, 1, 0, 0, 0, 0, 1, 1)]
        p = sw.panel([sw.Row("two", 0, 0, t, ZERO) for t in examples])
        q = p["contrasts"]["interaction"]["gain"]
        self.assertEqual(q, dict(counts=[1, 0, 0, 0, 1], net=0, low=0, high=0, win=1, loss=1))
        self.assertEqual(p["hits"]["X"]["forfeited"], 1)
        self.assertEqual(p["contrasts"]["X-111"]["gain"]["high"], -1)

    def test_radius_and_direction(self):
        for panels in (((0, 0), (0,)), ((-2, 1, 0), (0, 2)), ((1, 1), (1, 0, -1))):
            freq = Counter(sum(draw) for draw in product(*(p for p in panels for _ in p)))
            net = sum(map(sum, panels))
            result = sw.mass_band([Counter(p) for p in panels], dict(net=net, low=net-1, high=net+1), 300)
            radius = result["radius"]
            self.assertEqual(result["total"], sum(freq.values()))
            self.assertEqual(result["below"], sum(v for j, v in freq.items() if abs(j-net) < radius))
            self.assertEqual(result["through"], sum(v for j, v in freq.items() if abs(j-net) <= radius))
            self.assertLess(300*result["below"], 299*result["total"])
            self.assertGreaterEqual(300*result["through"], 299*result["total"])
        for direction in (-1, 1):
            for bound in (0, 1):
                lo, hi = sorted((direction*bound, direction*2))
                g = dict(net=2*direction, low=lo, high=hi)
                result = sw.mass_band([Counter({direction: 2})], g, 300)
                self.assertEqual((result["radius"], result["sign"]), (0, direction*bound))
            g = dict(net=direction, low=direction, high=direction)
            boundary = sw.mass_band([Counter({direction: 1, 0: 1})], g, 300)
            self.assertEqual((boundary["radius"], boundary["sign"]), (1, 0))


class CheckCompact(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def test_preview_and_columns(self):
        for scores, step, slot in (([1, 0], 0, 0), ([1, 0], 1, 1), ([0, 1], 0, 1),
                                   ([0, 1], 1, 0), ([1, 1], 0, 0), ([1, 1], 1, 0)):
            for i in range(8):
                r = dict(iteration=step, preview=scores, slot=slot, consensus=7, minimum=5)
                y = tuple(int(i == j) for j in range(8))
                put(r, y, y)
                self.assertEqual(sw.projection(r), (y, y))
                p = r["primary"]
                p["cap"], p["tie"], p["length"] = p["tie"], [0]*18, [24]*18
                self.assertEqual(sw.projection(r), (y, y))
                r["slot"] ^= 1
                with self.assertRaises(AssertionError):
                    sw.projection(r)

    def test_reject_malformed_records(self):
        source = self.data["examples"]
        for k, v in (("group", 1), ("iteration", 2), ("display", 1), ("slot", 1-source[0]["slot"]),
                     ("swapped", 2), ("annotated", 1), ("preview", [1, 2]), ("minimum", 4),
                     ("consensus", 9), ("group", False)):
            rows = source.copy()
            rows[0] = {**source[0], k: v}
            with self.subTest(field=k), self.assertRaises(AssertionError):
                list(sw.rows(rows))
        for k, idx, v in (("score", 9, 1), ("votes", 15, 0), ("length", 5, 0), ("tie", 2, 2),
                          ("cap", 12, 1), ("first", 5, 1), ("score", 13, True)):
            rows = source.copy()
            rows[0] = deepcopy(rows[0])
            rows[0]["primary"][k][idx] = v
            with self.subTest(field=k), self.assertRaises(AssertionError):
                list(sw.rows(rows))
        with self.assertRaises(AssertionError):
            list(sw.rows(source[:-1]))
        with self.assertRaises(ValueError):
            sw.unique([("score", 0), ("score", 1)])

    def test_single_compact_file(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/"split_weights/tweval7.json.gz"
            path.parent.mkdir()
            path.write_bytes(gzip.compress(json.dumps(self.data).encode()))
            ans = sw.analyze(root)
            path.write_bytes(gzip.compress(json.dumps({**self.data, "name": "mseval7"}).encode()))
            with self.assertRaises(AssertionError):
                sw.read(root)
        panels = ans["panels"]
        self.assertEqual(set(panels), {"familiar", "single", "two", "U", "evaluation", "pool"})
        self.assertEqual((panels["pool"]["pairs"], panels["pool"]["n"]["all"]), (693, 4220))
        self.assertEqual(panels["familiar"]["contrasts"]["interaction"]["all"]["net"], 2176)
        ev = panels["evaluation"]
        self.assertEqual(ev["pairs"], 557)
        self.assertEqual(ev["n"], dict(all=3132, gain=3, both_wrong=3128, correct=1, errors=3131))
        self.assertEqual(ev["flags"]["111"], 1)
        self.assertEqual((ev["marked"], ev["hits"]["Mask"]["lost"]), (1, 1))
        self.assertEqual(ev["preview_errors"], sum(r["annotated"] != r["slot"] for r in self.data["examples"][1088:]))
        self.assertGreater(ev["preview_errors"], 0)
        tests = ans["family"]
        self.assertEqual(set(tests), {t+"."+m for t, m in product(TERMS, SETS)})
        for test in tests.values():
            self.assertEqual(test["denominator"], 300)
            self.assertEqual([sum(c for _, c in h) for h in test["histograms"]], [157, 226, 174])
            self.assertLess(300*test["below"], 299*test["total"])
            self.assertGreaterEqual(300*test["through"], 299*test["total"])
        self.assertEqual(tests["interaction.all"]["net"], [4, 4, 4])
        self.assertEqual(tests["interaction.gain"]["net"], [1, 1, 3])
        self.assertEqual(tests["interaction.both_wrong"]["net"], [2, 0, 2])
        self.assertEqual(tests["interaction.gain"]["histograms"],
                         [[[-2, 1], [0, 155], [3, 1]], [[0, 226]], [[0, 174]]])
        self.assertEqual(tests["interaction.all"]["histograms"],
                         [[[-2, 1], [0, 155], [3, 1]], [[0, 225], [2, 1]], [[0, 173], [1, 1]]])
