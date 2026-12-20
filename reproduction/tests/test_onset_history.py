"""Independent checks for the anonymous onset calculator. Uses only local grade files."""
from itertools import product
import unittest

import numpy as np

from rerun import onset_history as calc


class OnsetHistory(unittest.TestCase):
    def test_all_flag_patterns(self):
        # Exhaust every consistent ternary six-call pattern. Independently filter
        # a table of all 256 binary eight-call assignments by the fixed bits.
        candidates = np.array(list(product(range(2), repeat=8)))
        b, m, c, o, bb, mm, cc, oo = candidates.T
        full = np.where((b == 0) & (o == 1), 2*m + c, 0)
        question = np.where((bb == 0) & (oo == 1), 2*mm + cc, 0)
        forward = (full == 1) & (question == 2)
        reverse = (full == 2) & (question == 1)
        score = np.array([0, -1, 1, 0])
        h, k = score[full], score[question]
        targets = np.column_stack((h, k, k-h, forward, reverse, forward | reverse))
        for a, x, y, z, u, v in product(range(3), repeat=6):
            pattern = (a, x, y, z, a, u, v, z)
            match = ((candidates == pattern) | (np.array(pattern) == 2)).all(axis=1)
            shared = match & (b == bb) & (o == oo)
            values = [*targets[shared].T, (k-h)[match]]
            self.assertEqual(calc.extrema(pattern), [(min(q), max(q)) for q in values])

    def test_constants_and_exact_zero(self):
        deviations = np.array([[0, 0], [-1, 0], [1, 0]], dtype=np.int64)
        variances, q, below, equal = calc.critical_value(deviations, 2)
        self.assertEqual((variances, q, below, equal), ([1, 0], 1, 1, 2))
        self.assertEqual(calc.estimate(1, 8, 1, q)["sign"], "open")
        self.assertEqual(calc.estimate(1, 8, 1, q)["low"], 0)
        constant = calc.estimate(1, 8, 0, q)
        self.assertEqual(constant["sign"], "constant")
        self.assertNotIn("low", constant)
        self.assertIsNone(calc.critical_value(deviations[:, 1:], 2)[1])

    def test_reject_bad_rows(self):
        key = "mceval7"
        grid = calc.read(calc.DATA / "grids" / (key + ".json.gz"))
        extra = calc.read(calc.DATA / calc.SUPPLEMENT)[key]
        row = extra["examples"][0]
        for name in calc.EXTRA:
            row[name][8] ^= 1
            with self.assertRaises(AssertionError):
                calc.joined(key, grid, extra)
            row[name][8] ^= 1
        row["iteration"] += 1
        with self.assertRaises(AssertionError):
            calc.joined(key, grid, extra)
        row["iteration"] -= 1
        grid["examples"][0]["slot"] ^= 1
        with self.assertRaises(AssertionError):
            calc.joined(key, grid, extra)

    def test_replay(self):
        result = calc.report()
        self.assertEqual(result["bootstrap"]["contrasts"], 24)
        self.assertEqual(result["panels"]["mheval7"]["default"]["gains"], 134)
        bank = calc.read(calc.DATA / calc.SUPPLEMENT)
        rng = np.random.Generator(np.random.PCG64(261397))
        all_draws, levels = [], []
        for keys in (("mheval3", "mheval7"), ("mceval3", "mceval7")):
            columns = []
            for key in keys:
                grid = calc.read(calc.DATA / "grids" / (key + ".json.gz"))
                panel = result["panels"][key]
                for label, full, question in (("default", "whole_prefix", "score"),
                                               ("literal", "whole_exact", "exact")):
                    report = panel[label]
                    totals = np.zeros((grid["groups"], 3), np.int64)
                    counts = np.zeros((4, 4), np.int64)
                    clear = np.zeros_like(counts)
                    strata = {f"{b}{o}": [0, 0, 0] for b, o in product(range(2), repeat=2)}
                    for old, add in zip(grid["examples"], bank[key]["examples"], strict=True):
                        row = old | add

                        def pick(field):
                            oriented = row[field][::-1] if row["slot"] else row[field]
                            return [oriented[i] for i in (4, 5, 7, 8)]

                        b, m, c, o = pick(full)
                        bb, mm, cc, oo = pick(question)
                        self.assertEqual((b, o), (bb, oo))
                        entries = strata[f"{b}{o}"]
                        entries[0] += 1
                        entries[1] += m-c
                        entries[2] += mm-cc
                        if b == 0 and o == 1:
                            index = 2*m+c, 2*mm+cc
                            counts[index] += 1
                            if not any(any(pick(f)) for f in ("cap", "whole_cap", "tie", "whole_tie")):
                                clear[index] += 1
                            totals[row["group"]] += (m-c, mm-cc, mm-cc-m+c)
                    self.assertEqual(counts.tolist(), report["matrix"])
                    self.assertEqual(int(clear[1, 2]), report["clear_C_to_M"])
                    self.assertEqual(int(clear[2, 1]), report["clear_M_to_C"])
                    self.assertEqual(report["strata"], {k: dict(n=n, full=a, question=b, change=b-a)
                                                        for k, (n, a, b) in strata.items()})
                    for i, field in enumerate(("H_full", "H_question", "delta_H")):
                        self.assertEqual(report[field]["numerator"], totals[:, i].sum())
                        levels.append(report[field])
                    columns.append(totals)
            # Independent multiplicity-matrix implementation in percentage points.
            values = np.column_stack(columns)
            n = len(values)
            out = np.empty((100_000, 12))
            for i in range(0, len(out), 1000):
                idx = rng.integers(n, size=(1000, n)) + np.arange(1000)[:, None]*n
                mult = np.bincount(idx.ravel(), minlength=1000*n).reshape(-1, n)
                out[i:i+1000] = ((mult-1) @ values) * (100 / (8*n))
            all_draws.append(out)
        differences = np.column_stack(all_draws)
        se = differences.std(0, ddof=1)
        maxima = np.max(abs(differences[:, se > 0] / se[se > 0]), axis=1)
        critical = sorted(maxima)[94_999]
        self.assertAlmostEqual(result["bootstrap"]["critical"], critical, places=10)
        for row, sd in zip(levels, se, strict=True):
            self.assertAlmostEqual(row["se"], sd, places=10)
            if sd > 0:
                self.assertAlmostEqual(row["low"], row["point"]-critical*sd, places=10)
                self.assertAlmostEqual(row["high"], row["point"]+critical*sd, places=10)


if __name__ == "__main__":
    unittest.main()
