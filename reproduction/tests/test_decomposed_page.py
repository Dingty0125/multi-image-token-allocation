"""Exact toy checks for the two-page suffix experiment, independent of the model."""
from fractions import Fraction as F
from itertools import product
import unittest

import numpy as np
from analysis import decomposed_page as d


class Checks(unittest.TestCase):
    def test_limits(self):
        from rerun.page_decomposition_jobs import _resource_limits
        a,b,c=5.471606018021703,3.090583293698728,2.403053129091859
        self.assertEqual(_resource_limits(a,b,c,97477),dict(projected=3394,disk_min=3*2**30))
        self.assertEqual(_resource_limits(a,b,c,1000000)["disk_min"],2**30+4986000000)
        with self.assertRaisesRegex(RuntimeError,"projection"):
            _resource_limits(a,b,c*4,97477)
        with self.assertRaises(ValueError):
            _resource_limits(a,float("nan"),c,97477)

    def test_admission(self):
        import json
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from io import StringIO
        from contextlib import redirect_stdout
        from rerun import page_decomposition_jobs as jobs

        probes = [dict(orders=27,checks=2916,max_error=1.e-9), dict(name="dcsm7",checked=36)]
        for error in (0,1,None):
            trial=[dict(row) for row in probes]
            if error is not None:
                trial[error]["checks" if error==0 else "checked"] -= 1
            reports=[SimpleNamespace(stdout=json.dumps(row)) for row in trial]
            reply=dict(projected=3000,disk_min=3*2**30)
            with patch.object(jobs,"development",return_value=reply), \
                 patch.object(jobs.subprocess,"run",side_effect=reports) as runner, \
                 redirect_stdout(StringIO()) as text:
                if error is None:
                    jobs.admission(Path("work"))
                    self.assertEqual(json.loads(text.getvalue()),reply)
                    self.assertEqual(runner.call_count,2)
                else:
                    with self.assertRaises(AssertionError):
                        jobs.admission(Path("work"))
                    self.assertEqual(text.getvalue(),"")
                for call in runner.call_args_list:
                    self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"],"")
                    self.assertTrue(call.kwargs["check"])

    def test_checked_export(self):
        import gzip
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from rerun import decomposed_page_check as checker

        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            refs=root/"data"/"decomposed_page"
            ref=refs/"dceval7.json.gz"
            staged=root/"work"/ref.name
            got={"name":"dceval7","groups":173}
            with patch.object(checker,"HERE",root/"rerun"), patch.object(checker,"EXPORT",refs):
                for dest in (ref,root/"data"/"other.json.gz"):
                    with self.assertRaisesRegex(ValueError,"reference tree"):
                        checker.export_records("dceval7",got,dest,True)
                self.assertFalse(ref.exists())
                with self.assertRaises(FileNotFoundError):
                    checker.export_records("dceval7",got,staged,True)
                self.assertFalse(staged.exists())
                refs.mkdir(parents=True)
                raw=gzip.compress(json.dumps(got).encode(),mtime=0)
                ref.write_bytes(raw)
                with self.assertRaisesRegex(ValueError,"differ"):
                    checker.export_records("dceval7",dict(got,groups=172),staged,True)
                self.assertFalse(staged.exists())
                with self.assertRaisesRegex(ValueError,"development"):
                    checker.export_records("dcsm7",None,staged,True)
                self.assertFalse(staged.exists())
                checker.export_records("dceval7",got,staged,True)
                self.assertEqual(ref.read_bytes(),raw)
                self.assertEqual(got,json.loads(gzip.decompress(staged.read_bytes())))
                saved=staged.read_bytes()
                with self.assertRaises(FileExistsError):
                    checker.export_records("dceval7",dict(got,groups=172),staged)
                self.assertEqual(saved,staged.read_bytes())

    def test_extremes(self):
        # Try each variable fixed to a quarter step or free on [0,1].
        vals = [F(i, 4) for i in range(5)]
        for u, v, a, b in product([None, *vals], repeat=4):
            o, h, x, y = (F(3, 4) if z is None else z for z in (u, v, a, b))
            low_a, high_a = (0, 1) if a is None else (x, x)
            low_b, high_b = (0, 1) if b is None else (y, y)
            fo, fh = u is None, v is None
            ab = d.gap_limits(o, h, fo, fh, (low_a, high_a), (low_b, high_b))
            any_pair = (max(low_a, low_b), max(high_a, high_b))
            any_bound = d.menu.limits(o, h, fo, fh, any_pair)
            double, pair = [], []
            for r, s, t, w in product(*(vals if z is None else [z] for z in (u, v, a, b))):
                def gain(value):
                    return min(max(value - r, 0), max(s - r, 0))
                pair.append(gain(t) - gain(w))
                # O appears twice. Both copies always use the same r.
                double.append(2 * gain(max(r, t, r, w)) - max(s - r, 0))
            self.assertEqual((min(pair), max(pair)), ab)
            self.assertEqual((min(double), max(double)), any_bound)

    def test_steps(self):
        x = dict.fromkeys(d.ARMS, 0)
        x.update(Hard=1, U=1, D=F(3, 4), Z=F(1, 2))
        prev = [1] + [0] * 10 + [x["Z"]]
        flags = dict.fromkeys(x, False)
        arms, tests = d.record(x, flags, prev, [False] * 12)
        self.assertEqual([arms[k][7] for k in ("A11", "A12", "A13")], [F(1, 2), F(3, 4), 1])
        self.assertEqual(tests["D-U"], (-F(1, 4),) * 3)
        self.assertEqual(tests["D-Z"], (F(1, 4),) * 3)
        flags["Hard"] = flags["O"] = True
        fx = [False] * 12
        fx[0] = fx[d.menu.O] = True
        _, tests = d.record(x, flags, prev, fx)
        self.assertEqual(tests["D-Z"][1:], (0, F(1, 4)))
        self.assertEqual(tests["A13"][1:], (0, 1))
        flags["D"] = True
        _, tests = d.record(x, flags, prev, fx)
        self.assertEqual(tests["D-Z"][1:], (-F(1, 2), F(1, 2)))

    def test_anchors(self):
        x = dict.fromkeys(d.ARMS, 0)
        x.update(Hard=1, O=1)
        prev = [1] + [0] * 11
        prev[d.menu.O] = 1
        fx = [False] * 12
        flags = dict.fromkeys(x, False)
        flags["O"] = fx[d.menu.O] = True
        arms, tests = d.record(x, flags, prev, fx)
        self.assertEqual(arms["A11"][2], 1)
        for key in d.MAJORITY:
            self.assertEqual(tests[key], (0, -1, 0))
        self.assertEqual(tests["D-Z"], (0, 0, 0))
        with self.assertRaises(AssertionError):
            d.record(x, flags, prev, [False] * 12)

    def test_orders(self):
        self.assertEqual(d.ORDER, (159 * (d.DRAWS + 1) + 159) // 160)
        self.assertEqual(len(d.TESTS), 8)
        self.assertEqual(d.SEED, 26122055)
        self.assertEqual(d.DRAWS, 120000)
        self.assertEqual(d.INDEX[0][1:5], (8, 13, 7, 5))
        self.assertEqual(d.INDEX[1][1:5], (0, 4, 2, 3))

    def test_flags(self):
        raw = {k: np.zeros((6, 8), int) for k in ("score", "tie", "first", "cap")}
        raw["score"][:4, 2] = 1
        raw["score"][4, 4] = 1
        raw["tie"][:3, 4] = 1
        raw["first"][:2, 4] = 1
        raw["cap"][1:3, 2] = 1
        x = d.agreement(raw)["different"]
        self.assertEqual((x["marked"], x["first"], x["late_only"]), (3, 2, 1))
        self.assertEqual((x["first_cap"], x["late_only_cap"], x["cap"]), (1, 1, 2))
        self.assertEqual((x["unmarked_D_ahead"], x["unmarked_Z_ahead"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
