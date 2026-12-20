import unittest
from analysis.page_gaps import distribution,summarize


class Boundaries(unittest.TestCase):
    def test_adjacent(self):
        obj=distribution([dict(pixel=list(range(4)),scores=[[2,1,2,-2]]),
                          dict(pixel=list(range(5)),scores=[[8,7,6,1,9],[8,7,6,3,2]])])
        self.assertEqual(obj['queries'],3)
        a=obj['cutoffs']
        self.assertEqual(a['1']['all']['ties'],1)
        self.assertEqual(a['1']['all']['median'],1)
        self.assertEqual(a['1']['touches_tail']['questions'],1)
        self.assertEqual(a['1']['away_from_tail']['questions'],1)
        self.assertEqual(a['4']['no_boundary'],1)
        self.assertEqual(a['4']['all']['questions'],2)
        self.assertEqual(a['4']['all']['median'],3)
        self.assertEqual(a['5']['no_boundary'],3)
        self.assertEqual(a['5']['all'],dict(questions=0,ties=0))

    def test_order_stats(self):
        self.assertEqual(summarize(list(range(20)))['p95'],18)
        self.assertEqual(summarize(list(range(20)))['p05'],0)
        self.assertEqual(summarize(list(range(21)))['p05'],1)
        with self.assertRaises(AssertionError):summarize([float('nan')])
        with self.assertRaises(AssertionError):summarize([-1e-9])


if __name__=='__main__':unittest.main()
