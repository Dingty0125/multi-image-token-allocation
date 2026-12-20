import itertools
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None,'requires numpy for receipt data')
class Switches(unittest.TestCase):
    def test_sharp(self):
        from analysis.switches import cell_bounds
        for n in range(6):
            for m,k in itertools.product(range(n+1),repeat=2):
                both = [len(set(range(m)) & set(b)) for b in itertools.combinations(range(n),k)]
                self.assertEqual(cell_bounds(m,k,n), [min(both),max(both)])
        with self.assertRaises(ValueError):
            cell_bounds(5,4,2)

    def test_change(self):
        from analysis.switches import table
        data = [(-1,1),(-1,1),(1,-1),(-1,0),(0,-1),(0,-1),(0,0)]
        r = table(data)
        self.assertEqual(r['matrix'],[[0,1,2],[2,1,0],[1,0,0]])
        self.assertEqual([r[x] for x in ('net_strict','net_tie','delta')],[2,-1,1])
        self.assertEqual(r['bound_M'],[0,2])
        for i,j in itertools.product((-1,0,1),repeat=2):
            self.assertEqual(table([(i,j)])['delta'],j-i)
        self.assertEqual(table([])['n'],0)
        with self.assertRaises(ValueError):
            table([(-2,1)])

    def test_conditions(self):
        from analysis.switches import classify
        good = [(0,1)]*4
        trace = [(0,0),(1,0),(0,0),(0,0)]
        self.assertEqual(classify(good,trace), [1,1,1,1,1,0])
        good[1] = (1,1)
        self.assertEqual(classify(good,trace), [1,1,1,0,1,0])
        self.assertEqual(classify([(0,0)]*4,trace), [1,1,0,0,0,0])
        good[-1] = (1,0)
        self.assertEqual(classify(good,trace), [1,0,0,0,0,0])
        with self.assertRaises(ValueError):
            classify(good,trace[:-1])

    def test_trace(self):
        from rerun.switches import traces
        import copy
        lookup = [{'B':0,'O':1},{'B':0,'O':2}]
        settings = [{'lookup':dict(native=lookup,fixed=lookup)}]*4
        record = dict(pred='12',generated=2,capped=False)
        ans = [dict(outputs=[copy.copy(record) for j in range(3)]) for i in range(4)]
        ans[2]['outputs'][0]['pred']=' 12'
        ans[0]['outputs'][1]['generated']=1
        ans[1]['outputs'][2]['capped']=True
        self.assertEqual(traces(settings,ans,0),[[0,0],[0,1],[1,1],[0,1],[0,0],[0,1],[1,1]])
        self.assertEqual(traces(settings,ans,1),[[0,0],[0,1],[1,0],[0,0],[0,0],[0,1],[1,0]])

if __name__ == '__main__':
    unittest.main()
