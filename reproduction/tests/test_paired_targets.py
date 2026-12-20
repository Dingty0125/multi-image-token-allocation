"""Independent checks of repeated errors, shared calls and sensitivity bounds."""
from itertools import product, combinations
from io import StringIO
import csv
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from paired_targets import (HEADER, analyze, check_extremes, drop_count, gain, line,
                            read_csv, terms)
from analysis.target_pairs import (COLUMNS, cross_metrics, indices, pairs, predicted,
                                   route_options)


class TestPairedTargets(TestCase):
    def test_two_definitions(self):
        # All 4096 outcomes, including baseline failures without O success.
        for raw in product((0, 1), repeat=12):
            a, b = raw[:6], raw[6:]
            t = terms(a, b)
            strict = (a[:2] == b[:2] == (0, 1))
            joint = bool(a[1] and b[1] and not (a[0] and b[0]))
            self.assertEqual(t["joint"]["G"], joint)
            self.assertEqual(t["repeated"]["G"], strict)
            self.assertEqual(t["extra"]["G"], joint and not strict)
            self.assertEqual(t["pooled_other11"]["G"], t["extra"]["G"])
            self.assertEqual(t["pooled_shared"]["G"], 2*strict)
            for key, m, c in (("P", 2, 3), ("Q", 4, 5), ("X", 4, 3)):
                signed = a[m]*b[m]-a[c]*b[c]
                self.assertEqual(t["repeated"][key], strict*signed)
                self.assertEqual(t["joint"][key], joint*signed)
                self.assertEqual(t["pooled_all"][key],
                                 int(gain(a))*(a[m]-a[c])+int(gain(b))*(b[m]-b[c]))

    def test_five_lines(self):
        # Any nonempty local set of the five possible endpoint pairs.
        forms = ((-1, -1), (0, -1), (0, 0), (0, 1), (1, 1))
        for n in range(1, 6):
            for pts in combinations(forms, n):
                entries = []
                for a, b in pts:
                    entries.append({test+"."+k: v for k in ("P", "Q", "X")
                                    for test, v in (("repeated", a), ("joint", b))})
                check_extremes(entries)
                for select in (min, max):
                    for i in range(9):
                        actual = select((8-i)*a+i*b for a, b in pts)
                        x, y = (select(v) for v in zip(*pts))
                        self.assertEqual(actual, (8-i)*x+i*y)
        self.assertEqual(line(-4, 65)["root"], "4/69")
        self.assertIsNone(line(0, 0)["root"])
        self.assertIsNone(line(-4, -1)["root"])

    def test_deletion(self):
        for n in range(1, 5):
            types = ((-2, -2), (-1, 0), (0, 0), (0, 1), (1, 1), (1, 3))
            for sample in product(types, repeat=n):
                ok = 1 if sum(v[0] for v in sample) > 0 else (
                    -1 if sum(v[1] for v in sample) < 0 else 0)
                want = None
                for i in range(n):
                    if any(sum(min(ok*a, ok*b) for a, b in left) <= 0
                           for left in combinations(sample, n-i)):
                        want = i
                        break
                self.assertEqual(drop_count(sample), want)

    def test_flags_changed_membership(self):
        a = ((0, 1, 0, 1, 1, 0), (1, 0, 0, 0, 1, 0))
        b = ((1, 1, 1, 1, 1, 0), (1, 0, 0, 0, 0, 0))
        data = analyze([(42, [(a, b)])])
        self.assertEqual(data["rows"]["extra"]["Q"], 1)
        self.assertEqual(data["free"]["bounds"]["repeated.Q"], [0, 1])
        self.assertEqual(data["free"]["bounds"]["joint.P"], [-1, 0])
        self.assertEqual(data["free"]["bounds"]["joint.Q"], [0, 1])
        # Joint and repeated control grades share calls.
        self.assertEqual(data["free"]["bounds"]["extra.Q"], [0, 1])

    def test_cue_order_and_physical_images(self):
        a = {"preview": [1., 1.], "iteration": 0, "display": 0}
        b = {"preview": [0., 1.], "iteration": 0, "display": 1}
        self.assertEqual(predicted(a), 0)
        self.assertEqual(route_options(a, b, "either"), [(0, 1)])
        b["iteration"] = 3
        self.assertEqual(route_options(a, b, "either"), [(0, 1), (1, 0)])
        for name, count in (("two", 904), ("familiar", 544), ("single", 314)):
            for order in ((True,) if name == "single" else (False, True)):
                used = list(indices(name, order))
                self.assertEqual(len(used), count)
                self.assertEqual(sorted(v for row in used for v in row), list(range(count*2)))
                if not order:
                    self.assertEqual(used[:4], [(0,3), (2,1), (4,7), (6,5)])
        self.assertEqual(COLUMNS[1], (4, 0, 3, 1, 12, 10))
        with self.assertRaises(ValueError):
            list(indices("single", False))

    def test_cross_keeps_grades_shared(self):
        rows = ((0,1,1,0,1,1), (0,1,0,1,1,0), (1,1,1,0,1,0), (0,1,1,1,0,1))
        data = cross_metrics(rows)
        self.assertEqual(data["repeated.G"], 0)
        self.assertEqual(data["repeated.Q"], -1)
        self.assertEqual(data["joint.G"], 0)

    def test_csv(self):
        def parse(s):
            with patch.object(Path, "open", return_value=StringIO(s)):
                return analyze(read_csv(Path("x.csv")))
        header = ",".join(HEADER) + "\n"
        a = "17,q,A,0,1,0,1,0,1\n"
        b = "17,q,B,0*,1,0,1,1,0\n"
        self.assertEqual(parse(header+b+a)["free"]["bounds"]["repeated.P"], [-1, 0])
        for bad in (a+b, header, header+a, header+a+a+b, header+a+b.replace("0*", "2")):
            with self.assertRaises(ValueError):
                parse(bad)

        with self.assertRaises(csv.Error):
            parse(header+a+'17,q,B,0,1,0,1,1,"0')

    def test_published_examples(self):
        for tag, order, expected in (
                ("two", False, (38, -19, -4, -14, 142, 65)),
                ("familiar", False, (20, -11, 9, 2, 86, 35)),
                ("single", True, (14, -12, 0, -9, 49, 19))):
            t = analyze(pairs(tag, order))
            a, b = (t["rows"][k] for k in ("repeated", "joint"))
            self.assertEqual((a["G"], a["P"], a["Q"], a["X"], b["G"], b["Q"]), expected)
            if tag == "two":
                self.assertEqual(t["free"]["drops"]["repeated.Q"], 1)
                self.assertEqual([r["root"] for r in t["free"]["curves"]["Q"]], ["9/61", "1/73"])
