"""Compare the observed-string search to exhaustive subset evaluation."""
from itertools import combinations
import random
import unittest
try:
    import numpy
except ModuleNotFoundError:
    numpy = None
if numpy is not None:
    from analysis import reference_menu as search


@unittest.skipIf(numpy is None, 'NumPy required for the arrival study')
class CandidateChecks(unittest.TestCase):

    def test_all_subsets(self):
        rng = random.Random(148)
        for n in range(2, 9):
            for trial in range(20):
                h = [8]*n
                if trial%4 == 0:
                    h[0] = 0
                g = [min(c, rng.choice((0, 4, 5, 8))) for c in h]
                sim = [[8 if i == j else rng.choice((0,4,5,6,7)) for j in range(n)] for i in range(n)]
                w = [rng.randint(-4, 4) for _ in range(n-1)]
                w.append(-sum(w))
                for sign in (1, -1):
                    p = search.problem(dict(enumerate(w)), g, h, sim, sign)
                    def objective(a):
                        return sum(-sign*w[j]*(min(h[j], max([g[j]]+[sim[k][j] for k in a]))-g[j])
                                   for j in range(n))
                    all_values = [(objective(a), -r) for r in range(n+1) for a in combinations(range(n),r)]
                    opt, ids = search.optimum(*p)
                    self.assertEqual((opt,-len(ids)), max(all_values))
                    self.assertEqual(opt, objective(ids))
                    self.assertEqual(opt, search.by_witness(*p))

    def test_ties_and_no_crossing(self):
        self.assertEqual(search.threshold(0, [0, 0]), 0)
        self.assertEqual(search.threshold(6, [3, 3]), 2)
        self.assertIsNone(search.threshold(6, [3, 2]))

    def test_coupled_strings(self):
        p = search.problem({0:-1,1:-1,2:2}, [0,0,0], [8,8,8],
                           [[8,0,5],[0,8,5],[5,5,8]], 1)
        self.assertEqual(search.optimum(*p), (6,(0,1)))
        self.assertEqual(search.by_witness(*p), 6)
