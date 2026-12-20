from itertools import product
import unittest

try:
    import numpy as np
    from analysis.consistent import distance,invariant,ceilings
except ModuleNotFoundError as err:
    if err.name!='numpy':
        raise
    np = None


@unittest.skipIf(np is None,'Requires NumPy')
class ConsistencyTests(unittest.TestCase):
    def test_identity(self):
        rows = [dict(group=i//8,display=i//4%2,prompt=i%4,slot=(i//2%2)^(i%2)^(i//4%2)) for i in range(16)]
        self.assertEqual(invariant(rows),[0,1,0,1])
        for j in range(16):
            rows[j]['slot'] ^= 1
            with self.assertRaises(ValueError):
                invariant(rows)
            rows[j]['slot'] ^= 1
        with self.assertRaises(ValueError):
            invariant(rows[:-1])
        rows[1],rows[3] = rows[3],rows[1]
        with self.assertRaises(ValueError):
            invariant(rows)

    def test_transforms(self):
        def grid(groups):
            return np.asarray([[int(m==a) for a in range(2)] for m in groups])
        # An action changes with display only. Complementarity holds exactly.
        z = ceilings(grid([0,0,0,0,1,1,1,1]))
        self.assertEqual({k:int(v[0]) for k,v in z.items()},dict(both=4,swap=4,complement=8,free=8))
        t = ceilings(grid([0,1]*4))
        self.assertEqual({k:int(v[0]) for k,v in t.items()},dict(both=4,swap=8,complement=4,free=8))
        # Actions may differ between cues in the same pair.
        a = ceilings(grid([1,1,0,0]*2))
        self.assertTrue(all(v[0]==8 for v in a.values()))
        for s in (np.ones((4,3)),np.full((8,2),.5),np.ones((8,0))):
            with self.assertRaises(ValueError):
                ceilings(s)

    def test_all_binary_tables(self):
        # Exhaust all eight grades of one orbit with two actions and all 16 assignments.
        policies = list(product(range(2),repeat=4))
        actions = np.asarray(policies)
        valid = dict(both=[s for s in policies if len(set(s))==1],
                     swap=[s for s in policies if s[:2]==s[2:]],
                     complement=[s for s in policies if s[0]==s[1] and s[2]==s[3]],free=policies)
        gaps = {k:[min(sum(x!=y for x,y in zip(t,p)) for p in rows) for t in policies]
                for k,rows in valid.items()}
        for raw in product((0,1),repeat=8):
            g = np.array(raw).reshape(4,2)
            block = np.zeros((8,2),int)
            block[[0,1,4,5]] = g
            fast = ceilings(block)
            grades = g[np.arange(4)[None,:],actions].sum(axis=1).tolist()
            for k,dist in gaps.items():
                v = int(fast[k][0])
                for b in range(5):
                    best = max(x for x,y in zip(grades,dist) if y<=b)
                    self.assertEqual(best,min(max(grades),v+b))
                    needed = min((y for x,y in zip(grades,dist) if x>=b),default=None)
                    self.assertEqual(distance(b,v,max(grades)),needed)

    def test_invalid_counts(self):
        self.assertEqual(distance(3,2,4),1)
        self.assertIsNone(distance(4,2,3))
        self.assertEqual(distance(1,3,4),0)
        with self.assertRaises(ValueError):
            distance(1,3,2)
        with self.assertRaises(TypeError):
            distance(1.,1,3)

