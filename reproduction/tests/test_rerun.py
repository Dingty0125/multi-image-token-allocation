"""Offline checks for the rerun package, without loading any model."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rerun.inputs import CATEGORIES, HERE, MODULES, check_modules, environment, paths, prepare
from rerun.jobs import execute, plan, registry
from rerun.blind import decisions, design


class IndexTests(unittest.TestCase):
    def test_manifest(self):
        check_modules()
        data = list(paths(CATEGORIES))
        self.assertEqual(len(data), 82)
        self.assertEqual(len({a.relative for a in data}), len(data))
        self.assertEqual(sum(a.record['size'] for a in data), 41308703563)
        for a in data:
            for mirror in (False, True):
                urls = tuple(a.urls(mirror))
                self.assertTrue(urls and all(s.startswith('https://') for s in urls))
            self.assertFalse(a.relative.is_absolute())
            self.assertNotIn('..', a.relative.parts)
        self.assertEqual(environment()['HF_HUB_OFFLINE'], '1')

    def test_isolation(self):
        for folder in (HERE, HERE/'programs', HERE.parent):
            with self.assertRaises(ValueError):
                prepare(folder)
        with tempfile.TemporaryDirectory() as tmp:
            work = prepare(Path(tmp)/'work')
            self.assertEqual(prepare(work), work)
            all_scripts = {str(p.relative_to(work)) for p in work.rglob('*.py')}
            self.assertEqual(all_scripts, {key.removeprefix('programs/') for key in MODULES})
            first = work/min(all_scripts)
            first.write_text('# local modification')
            with self.assertRaises(ValueError):
                prepare(work)
            self.assertEqual(first.read_text(), '# local modification')

    def test_existing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            task = registry()['imptest3']
            (folder/task.key).mkdir()
            with patch('rerun.jobs.check_inputs'), patch('rerun.jobs.subprocess.run') as run:
                with self.assertRaises(FileExistsError):
                    execute([task],folder)
                run.assert_not_called()


class CommandTests(unittest.TestCase):
    def test_graph(self):
        jobs = registry()
        done = set()
        for t in plan(list(reversed(jobs))):
            self.assertNotIn(t.key, done)
            self.assertTrue(set(t.requires).issubset(done))
            self.assertEqual(jobs[t.key], t)
            self.assertIn('programs/'+t.command()[0], MODULES)
            self.assertGreater(t.blocks, 0)
            self.assertEqual(t.command()[4], t.key)
            offset = '118' if t.key in ('wtsearch3','wtretest3','wtwidth3','wtjoint3','wtfull3') else '0'
            self.assertEqual(t.options[:3], ('--offset',offset,'--limit'))
            if '--smoke' in t.options:
                self.assertEqual(int(t.options[3]), 1)
            done.add(t.key)
        self.assertEqual(set(jobs),done)
        with self.assertRaises(KeyError):
            plan(['unspecified'])

    def test_frozen_sources(self):
        for leaf, parents in [('mppevals', {'mppeval3'}),
                              ('e3deval7', {'e2deval7','mppeval7','mppeval3'}),
                              ('e3heval7', {'e2heval7','pheval7','mheval7','pheval3'}),
                              ('flips3', {'kheval3','pheval3'}),
                              ('wtjoint3', {'wtsearch3','pheval3','pheval7','yheval3'}),
                              ('wtfull3', {'wtsearch3','wtretest3','wtjoint3','pheval3','pheval7','yheval3'}),
                              ('wtwidth3', {'wtsearch3','wtretest3','pheval3','pheval7','yheval3'}),
                              ('wtretest3', {'wtsearch3','pheval3','pheval7','yheval3'}),
                              ('kdeval7', {'mppeval3','mppeval7'}),
                              ('jheval7', {'jhdev7','phdev3','pheval7','pheval3','rheval3'}),
                              ('ogtest7', {'obtest7','imptest7'}),
                              ('mceval7', {'pceval7','rceval7'}),
                              ('yceval3', {'pceval7','pceval3','rceval3'})]:
            order = plan([leaf,leaf])
            self.assertEqual(order[-1].key, leaf)
            self.assertTrue(parents.issubset({t.key for t in order[:-1]}))
            self.assertEqual(sum(t.key==leaf for t in order),1)


class BlindTests(unittest.TestCase):
    def test_log_summaries(self):
        self.assertEqual(decisions({5:[[-1,-3],[-2,-6]]}),{5:[-2.,-4.]})
        for bad in (([],[]),([-1],[-2,-3]),([1],[-1]),([-1],[float('nan')])):
            with self.assertRaises(AssertionError):
                decisions({1:bad})

    def test_transitive_exclusion(self):
        def row(qid, doc, pages):
            return dict(qid=qid,doc=doc,qlen=1,n=len(pages),page_ids=list(pages),
                        pages=['sha'+v for v in pages])
        a,b,c,d = [row(1,'a','ab'),row(2,'b','bc'),row(3,'b','defg'),row(4,'d','hi')]
        x,removed = design([a,b,c,d])
        self.assertEqual(removed,2)
        self.assertEqual(x,design([d])[0])
        self.assertEqual(x,design([d,c,b,a])[0])
        with self.assertRaises(AssertionError):
            design([dict(d,answer_page=0)])


if __name__ == '__main__':
    unittest.main()
