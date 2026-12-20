"""Work directory, one-process timing, immutable output and release checks."""
import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    from rerun import reader_jobs as r
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    r = None


@unittest.skipIf(r is None, 'NumPy is required')
class ReaderJobs(unittest.TestCase):
    def test_preview(self):
        with tempfile.TemporaryDirectory() as w:
            folder = Path(w)/'work'
            for stage in r.STAGES:
                with contextlib.redirect_stdout(io.StringIO()):
                    r.invoke(stage, folder)
            self.assertFalse(folder.exists())

    def test_prepare(self):
        with tempfile.TemporaryDirectory() as w:
            work = r.prepare(Path(w)/'work')
            self.assertEqual(work, r.prepare(work))
            for name in (*r.EXTRA, *r.records.SHARED):
                self.assertTrue((work/(name+'.py')).is_file())
            changed = work/'fetch_design.py'
            changed.write_text('different')
            with self.assertRaises(ValueError):
                r.prepare(work)
            self.assertEqual(changed.read_text(), 'different')

    def test_budget(self):
        def review():
            return dict(mode='dev', carry=14, ordinary_match=True, clock=dict(charged=886, peak=22999999999),
                        calibration=dict(math=dict(min_cos=.9901)),
                        forecast=dict(D=900, P=6300, remaining=6300, fits=True))
        self.assertEqual(r.budget(review()), 6300)
        for key, value in [('carry', 0), ('ordinary_match', False)]:
            item = review()
            item[key] = value
            with self.assertRaises(ValueError):
                r.budget(item)
        # Ignoring the previous stop would make this fit the time limit.
        item = review()
        item['forecast'] = dict(D=886, P=6314, remaining=6314, fits=True)
        with self.assertRaises(ValueError):
            r.budget(item)
        for field, key, value in [('forecast', 'P', 6301), ('forecast', 'remaining', 7000),
                                  ('forecast', 'fits', False), ('clock', 'peak', 23000000000),
                                  ('clock', 'charged', 887), ('forecast', 'D', 899)]:
            item = review()
            item[field][key] = value
            with self.assertRaises(ValueError):
                r.budget(item)
        item = review()
        item['calibration']['math']['min_cos'] = .99
        with self.assertRaises(ValueError):
            r.budget(item)

    def test_log(self):
        with tempfile.TemporaryDirectory() as w, contextlib.redirect_stdout(io.StringIO()):
            work = Path(w)
            log = work/'success.log'
            cmd = ['-c', 'print("one")']
            r.log_one(work, cmd, log, 15, True)
            a, b, c = log.read_text().splitlines()
            self.assertEqual(b, 'one')
            self.assertRegex(a, '^ACTIVE_START [0-9]+$')
            self.assertRegex(c, '^ACTIVE_STOP [0-9]+ 0$')
            with self.assertRaises(FileExistsError):
                r.log_one(work, cmd, log, 15, True)
            with self.assertRaises(subprocess.CalledProcessError):
                r.log_one(work, ['-c', 'raise SystemExit(17)'], work/'failed.log', 15, True)
            self.assertRegex((work/'failed.log').read_text().splitlines()[-1], '^ACTIVE_STOP [0-9]+ 17$')
            code = "import os; print(os.environ['HF_HUB_OFFLINE'], repr(os.environ['CUDA_VISIBLE_DEVICES']))"
            r.log_one(work, ['-c', code], work/'cpu.log', 15, False)
            self.assertEqual((work/'cpu.log').read_text(), "1 ''\n")


if __name__ == '__main__':
    unittest.main()
