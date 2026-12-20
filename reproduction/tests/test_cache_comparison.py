"""Linked grade examples and the anonymous Table 1 records."""
from fractions import Fraction as F
from unittest import TestCase
import cache_comparison as c


class TestCacheComparison(TestCase):
    def test_partial_credit(self):
        self.assertEqual(c.compare([(1, (F(1, 2), F(9, 10), F(1, 5), F(1, 2), F(4, 5)))])[1:3],
                         [(F(2, 5), 0, F(3, 10)), (0, F(3, 10), 0)])

    def test_table(self):
        photos, examples = c.photos(c.DATA)
        self.assertEqual(c.compare(photos), [(0, 0, 0), (351, 74, 322), (27, 5, 26),
                                              (356, 76, 328), (389, 79, 389)])
        report = c.table()
        self.assertIn("199   O 1011   Hard 1111   Z 1110", report)
        self.assertIn("235   O 1110   Hard 1111   Z 1110", report)
        self.assertIn("photos 82.78%   pages 6.92%", report)
        self.assertIn("photos 84.32%   pages 8.64%", report)
        pages = c.compare(c.pages(c.DATA))
        self.assertEqual([tuple(round(float(x), 3) for x in row) for row in pages],
                         [(0, 0, 0), (0.444, 2.021, 0.340), (0.157, 0.195, 0),
                          (0.489, 1.866, 0.425), (4.916, 2.461, 4.916)])

