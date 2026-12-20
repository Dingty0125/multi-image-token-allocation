from itertools import product,combinations
import unittest
import numpy as np
from analysis import recovery_groups as r


class Groups(unittest.TestCase):
    def test_every_binary_endpoint(self):
        t=np.array(list(product((0,1),repeat=8))).reshape(-1,2,4)
        panel=t[:,[0,0,1]]
        z=r.membership(panel)
        for v in z.values():
            self.assertEqual(v['matrix'],[[1]*4 for _ in range(4)])
            self.assertEqual((v['common'],v['lows'],v['highs']),(16,48,48))
            self.assertEqual([v[k] for k in ('shared','strict','leaving','entering','net')],[0]*5)
        fields=r.compute(panel,np.zeros((len(t),3),bool))
        for name in ('f1','n1'):
            f=fields[name+'.switch']
            self.assertEqual((sum(f==1),sum(f==-1)),(1,1))

    def test_group_removal(self):
        for row in product(range(-2,3),repeat=5):
            total=sum(row)
            p,q=r.min_omitted(row)
            if not total:
                self.assertEqual((p,q),(None,None))
                continue
            for strict,got in enumerate([p,q]):
                options=[5-size for size in range(1,6) for sub in combinations(row,size)
                         if total*sum(sub)<0 or not strict and sum(sub)==0]
                self.assertEqual(got,min(options) if options else None)

    def test_draws(self):
        y=np.array([[1,-1,0],[3,0,0],[0,-2,0],[4,0,0]])
        sd,crit=r.simulated(y,2037,31)
        rng=np.random.default_rng(31)
        values=np.array([y[rng.integers(4,size=4)].mean(axis=0)/8 for j in range(2037)])
        expected=np.std(y,axis=0)/(8*2)
        np.testing.assert_allclose(sd,expected)
        self.assertEqual(sd[2],0)
        test=np.abs((values-y.mean(axis=0)/8)[:,:2]/sd[:2]).max(axis=1)
        self.assertAlmostEqual(crit,sorted(test)[int(np.ceil(.95*2037))-1])
