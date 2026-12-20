"""Exercise the same category lookup as the launcher for every runnable target."""
import unittest
from rerun.inputs import paths
from rerun.jobs import registry,plan


class AssetPlans(unittest.TestCase):
    def test_all_jobs(self):
        for task in registry():
            with self.subTest(task=task):
                rows=plan([task])
                groups=sorted({x for t in rows for x in (*t.data.split('+'),t.model)})
                files=list(paths(groups))
                self.assertTrue(files)
                self.assertEqual(len(files),len({t.relative for t in files}))
                if task in ('pwsm3','pweval3'):
                    self.assertEqual(groups,['3b','pages'])
                    self.assertEqual(len(files),41)

    def test_preview_panel(self):
        jobs=plan(['pweval3','kdeval3','kdeval7'])
        self.assertTrue({'pwsm3','mppeval3','mppeval7'}<={j.key for j in jobs})
        groups=sorted({x for t in jobs for x in (*t.data.split('+'),t.model)})
        self.assertEqual(groups,['3b','7b','pages'])
        self.assertEqual(len(list(paths(groups))),55)


if __name__=='__main__':unittest.main()
