from fractions import Fraction as F
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from analysis import hard_page as study


class HardPage(unittest.TestCase):
    def test_orientation(self):
        self.assertEqual(study.ARMS, ("000", "001", "Keep", "H", "101", "X", "111", "Z"))
        x = np.tile(np.arange(18), (2, 1))
        x[:, 9::4] = x[:, :9:4]
        np.testing.assert_array_equal(study.orient(x, [0, 1]),
                                      [[4, 14, 7, 16, 15, 6, 8, 5], [4, 12, 1, 10, 11, 2, 0, 3]])
        for j in (9, 13, 17):
            bad = x.copy()
            bad[0, j] += 1
            with self.assertRaises(AssertionError):
                study.orient(bad, [0, 1])
        for bad in ([0, 2], [-1, 1], [False, True], [0.0, 1.0], [[1], [0]]):
            with self.assertRaises(AssertionError):
                study.orient(x, bad)

    def test_request_map_and_marks(self):
        # The last three inputs here are second references, with conflicting page labels.
        rows = []
        for i, ident in enumerate([*range(831), 0, 1, 2]):
            display = ident % 184
            slot = ident % 2
            rows.append(dict(group=display % 173, display=display, iteration=i,
                             input_group=ident, slot=slot, annotated=slot ^ int(i < 126),
                             score=[.5] * 18, exact=[0] * 18, cap=[0] * 18,
                             first=[0] * 18, tie=[0] * 18, length=[32] * 18))
        rows.sort(key=lambda r: tuple(r[k] for k in study.FIELDS))
        tags = [{k: r[k] for k in study.FIELDS} for r in rows]
        slots = [r["slot"] for r in rows]
        data = dict(name="hpeval7", groups=173, examples=rows)
        # Separate references may have different grades, never different generation flags.
        rows[0]["score"][3] = .75

        def read():
            with patch.object(study, "load", side_effect=[data, dict(examples=tags)]):
                return study.read(study.DATA, "hpeval7", slots)

        _, raw, single, membership = read()
        self.assertEqual((single.sum(), membership["inputs"]), (828, 831))
        self.assertEqual(raw["cap"].sum(), 0)
        for field, j, bad in (("score", 2, .499), ("score", 2, float("nan")),
                              ("score", 2, 1.), ("score", 9, .9), ("exact", 2, True),
                              ("tie", 2, 1), ("first", 2, 1), ("length", 2, 33)):
            with self.subTest(field=field, value=bad):
                saved = rows[0][field][j]
                rows[0][field][j] = bad
                with self.assertRaises(AssertionError):
                    read()
                rows[0][field][j] = saved
        rows[-1]["length"][1] = 31
        rows[-1]["cap"][1] = 1
        with self.assertRaises(AssertionError):
            read()
        rows[-1]["cap"][1] = 0
        rows[-1]["length"][1] = 1
        rows[-1]["tie"][1] = 1
        with self.assertRaises(AssertionError):
            read()
        rows[-1]["tie"][1] = 0
        tags[0]["iteration"] += 1
        with self.assertRaises(AssertionError):
            read()

    def test_binary_overlap(self):
        z = np.array(list(product((0, 1), repeat=8)))
        np.testing.assert_array_equal(study.credits(z), z * (1 - z[:, [0]]) * z[:, [6]])
        self.assertEqual(study.TERMS, ("X-H", "Z-H", "H-111", "X-101", "X-Keep", "Z-111", "X-Z",
                                      "kept.X-H", "kept.Z-H", "kept.X-101", "kept.X-Keep", "kept.X-Z"))
        self.assertEqual(study.DESCRIPTIVE, ("kept.H-111", "kept.Z-111"))

    def test_component_denominator_and_removal(self):
        z = np.array([[0, 0, 0, .5, 1, 1, 1, 0], [.5, 0, .5, 1, .5, .5, .75, 1],
                      [.75, 0, 1, 1, 0, 0, .5, 1]])
        full = study.levels(z, [2, 2, 5])
        self.assertEqual(full["positive"], dict(records=2, components=1))
        self.assertEqual(full["all"]["H"], 87.5)
        self.assertEqual(full["kept"]["H"], 18.75)
        self.assertEqual(full["kept"]["111"], 31.25)
        self.assertEqual(full["effects"]["X-H"], -50.)
        self.assertEqual(full["gains"]["X-H"], 12.5)
        self.assertEqual(full["losses"]["X-H"], 62.5)
        self.assertEqual(full["effects"]["kept.X-H"], 6.25)
        self.assertEqual(full["forfeited"]["H"], 12.5)
        self.assertEqual(full["forfeited"]["Z"], 25.)
        self.assertEqual(study.levels(z[[0, 2]], [2, 5])["effects"]["X-H"], -25.)

    def test_regrading_by_common_thresholds(self):
        # Independent quarter-grid oracle, including interior knots and both anchors.
        z = [2, 0, 3, 4, 2, 3, 3, 0]
        pairs = ((5, 3), (7, 3), (3, 6), (5, 4), (5, 2), (7, 6), (5, 7))
        for mask in product((0, 1), repeat=7):
            flags = (mask[0], 0, *mask[1:])
            trials = np.array(list(product(*(range(5) if f else (v,)
                                             for f, v in zip(flags, z, strict=True)))))
            kept = np.zeros_like(trials)
            for level in range(1, 5):
                gain = (trials[:, [0]] < level) & (trials[:, [6]] >= level)
                kept += (trials >= level) & gain
            d = np.column_stack([x[:, i] - x[:, j] for x in (trials, kept) for i, j in pairs])
            expected = np.stack((d.min(axis=0), d.max(axis=0)), axis=1) / 4
            got = study.envelope(np.array(z) / 4, flags)
            np.testing.assert_array_equal(got, expected)
        # If the ordinary comparator is uncertain it cannot keep less than itself.
        limits = study.envelope(np.array(z) / 4, [1] * 8)
        for t in study.DESCRIPTIVE:
            self.assertEqual(limits[study.EFFECTS.index(t)].tolist(), [-1, 0])

    def test_fraction_bounds(self):
        q = [[0, 0, .5, .6, .5, .5, 1, 1], [0, 0, .5, .7, .5, .8, 1, 1]]
        flags = np.zeros((2, 8), dtype=bool)
        for term in ("X-H", "kept.X-H"):
            self.assertEqual(study.sensitivity(q, flags, [0, 1])[term], [0, 0])
        flags[0, 0] = True
        bounds = study.sensitivity(q, flags, [0, 1])
        self.assertEqual(bounds["X-H"], [0, 0])
        self.assertEqual(bounds["kept.X-H"], [0, 5])

    def test_joint_draws(self):
        self.assertEqual(study.ORDER, int(np.ceil((study.DRAWS - 1) * .95)) + 1)
        data = np.array([[1, 0, 2, 5], [2, 0, 5, -2], [-4, 0, 2, -1], [0, 0, 1, 4]])
        draws = 499
        order = int(np.ceil((draws - 1) * .95)) + 1
        est, meta = study.simultaneous(data, draws, order, study.SEED)
        rng = np.random.Generator(np.random.PCG64(26122017))
        resampled = data[rng.integers(4, size=(draws, 4))].mean(axis=1)
        live = [0, 2, 3]
        dev = (resampled - data.mean(axis=0))[:, live]
        sd = dev.std(axis=0, ddof=1)
        critical = np.quantile(np.max(np.abs(dev) / sd, axis=1), .95, method="higher")
        self.assertEqual(meta["calibrated"], 3)
        self.assertAlmostEqual(meta["critical"], critical)
        self.assertIsNone(est[1]["low"])
        for j, s in zip(live, sd, strict=True):
            self.assertAlmostEqual(est[j]["se"], s)
            self.assertAlmostEqual(est[j]["high"], data[:, j].mean() + critical * s)

    def test_strict_decisions_before_rounding(self):
        # Both signs survive formatting to 0.0. A true zero must still block the decision.
        tiny = F(1, 10**330)
        b = F(3, 4)
        z = study.rational([[0, 0, b, b, b, b + j * tiny, 1, b - j * tiny] for j in (1, 2, 3)])
        group = [0, 1, 2]
        info = study.levels(z, group)
        info["status"] = {}
        bounds = study.sensitivity(z, np.zeros_like(z), group)
        bounds["kept.X-H"][0] = F()
        bounds["kept.Z-H"][1] = F()
        table = study.components(study.contrasts(z), group)
        sel = [study.EFFECTS.index(t) for t in study.TERMS]
        estimates, _ = study.simultaneous(table[:, sel], 200, 191, study.SEED)
        study.decide(info, bounds, estimates)
        for t, sign in (("X-H", 1), ("Z-H", -1)):
            e = info["intervals"][t]
            self.assertEqual(e["bounds"], [0., 0.])
            self.assertEqual(e["direction"], sign)
            self.assertEqual(F(e["bounds_exact"][0]), 200 * sign * tiny)
            self.assertEqual(info["status"]["kept." + t], "unresolved")
        self.assertEqual(info["status"]["H-111"], "constant")
        self.assertIsNone(info["intervals"]["H-111"]["direction"])
