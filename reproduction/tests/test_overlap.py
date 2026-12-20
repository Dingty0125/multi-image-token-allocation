import unittest
import itertools
from pathlib import Path
try:
    import numpy as np
    from analysis import overlap
except ModuleNotFoundError as exc:
    if exc.name!='numpy':
        raise
    np=None


@unittest.skipIf(np is None,'Requires numpy')
class TestOverlap(unittest.TestCase):
    def test_omissions(self):
        for n in range(1,6):
            for data in itertools.product((-2,-1,0,1,2),repeat=n):
                total=sum(data)
                minimum=next((j for j in range(n)
                      if any((total-sum(deleted))*total<=0 for deleted in itertools.combinations(data,j))),None)
                self.assertEqual(minimum,overlap.omit(list(data)))

    def test_conditional_draws(self):
        matrix=np.array([[1.,-1.],[7.,8.],[2.,4.]])
        mask=np.array([True,False,True])
        draws=np.array([[0,1,2],[3,0,0],[2,0,1]])/3
        point,obs=overlap.conditional(matrix,mask,draws)
        np.testing.assert_allclose(point,[1.5,1.5])
        np.testing.assert_allclose(obs,[[2,4],[1,-1],[4/3,2/3]])
        with self.assertRaises(ValueError):
            overlap.conditional(matrix,mask,np.array([[0,1,0]]))

    def test_nested_filters(self):
        if not overlap.PATH.exists():
            self.skipTest('requires the anonymous overlap table')
        rows=overlap.read()['rows']
        self.assertEqual([sum(r[j] for r in rows) for j in (1,2,3)],[166,97,67])
        self.assertEqual(len(set(r[4] for r in rows)),91)
        self.assertTrue(all(v[4]<=v[0] for v in rows))


if __name__=='__main__':
    unittest.main()
