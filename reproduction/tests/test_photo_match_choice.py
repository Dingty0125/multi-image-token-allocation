"""Test the isolated selector with new score lists and locked branch structure."""
import unittest

from photo_choices import isolated
from rerun.jobs import plan


class Photos(unittest.TestCase):
    def test_no_grade(self):
        self.assertEqual(isolated([[[1.,3.],[2.,4.]],[[1.,4.],[4.,4.]],[[0.,1.],[2.,4.]]]),
                         [0,0,1,0,0,1])

    def test_jobs(self):
        jobs=plan(["fmnew7"])
        order=[v.key for v in jobs]
        self.assertEqual(set(order),{"pheval7","phdev7","mheval7","rheval7","fmsm7","fmseen7","fmnew7"})
        for before,after in (("phdev7","fmsm7"),("pheval7","fmsm7"),("fmsm7","fmseen7"),
                             ("mheval7","fmseen7"),("fmseen7","fmnew7")):
            self.assertLess(order.index(before),order.index(after))
        for name,panel,count in (("fmsm7","dev",1),("fmseen7","familiar",136),("fmnew7","single",157)):
            t=jobs[order.index(name)]
            self.assertEqual(t.blocks,count)
            self.assertEqual(t.command(),["photo_match_run.py","--cache","cache/snapshots",
                                           "--out",name,"--panel",panel,"--exchange","all"])


if __name__=="__main__":unittest.main()
