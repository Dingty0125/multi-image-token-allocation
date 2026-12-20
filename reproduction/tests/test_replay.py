"""Tests of arm indexing and joint-grade arithmetic. No checkpoint or image required."""
from itertools import product
from math import inf,nan
import unittest
from analysis.grids import DATA, estimates, load, row_stats, table
from analysis.preview import FILE, choose, indices, replay, match


class Replay(unittest.TestCase):
    def test_slots(self):
        for bad in [(nan,0),(-inf,-1),(3,0),(0,-inf),(0,False)]:
            with self.assertRaises(ValueError):
                choose(bad)
        self.assertEqual(choose((-2,-2)),0)
        self.assertEqual(choose((-2,-1)),1)
        self.assertEqual(choose((-1,-2)),0)
        for d in (0,1):
            order = indices(d)
            self.assertEqual(order[4:],(9+d,11+d))
            # Direct indexing from the chosen amount and the rival's amount.
            for i,k in enumerate('BMCO'):
                n,m = 1+int(k in 'CO'), 1+int(k in 'MO')
                if d:
                    n,m = 2-n,2-m
                self.assertEqual(order[i],3*n+m)
                self.assertEqual(order[i],table(list(range(9)),d)[k])

    def test_threshold(self):
        # Integral over thresholds equals the grade. Check the full joint law.
        for d in (0,1):
            for vals in product((0,.25,.75,1),repeat=4):
                row = {'slot':d,'annotated':0,'exact':[0]*13}
                for j,z in zip(indices(d),vals):
                    row['exact'][j] = z
                data = row_stats(row,[],'exact')
                states = [k for k in data if k.startswith('type.')]
                self.assertEqual(sum(data[k] for k in states),1)
                self.assertEqual(data['O-B'],data['weight']+data['support'])
                self.assertEqual(data['M-C'],data['weight']-data['support'])
                for j,grade in enumerate(vals):
                    self.assertEqual(grade,sum(data[k] for k in states if k[5+j]=='1'))
                self.assertEqual(data['O-Wmax'],vals[3]-max(vals[:2]))
                self.assertEqual(data['Jmax'],max(vals))

    @unittest.skipUnless(FILE.is_file(), 'no preview data')
    def test_annotations_after_routing(self):
        slots = replay()
        self.assertEqual(len(slots),834)
        self.assertEqual(slots.count(1),409)
        for path in DATA.glob('mppeval*.json.gz'):
            self.assertEqual(match(slots,path.name.split('.')[0]),708)

    def test_records(self):
        paths = list(DATA.glob('*.json.gz'))
        for path in paths:
            src = load(path)
            for field in ('score','exact'):
                z = estimates(src,field)
                self.assertAlmostEqual(z['O-B'],z['weight']+z['support'])
                self.assertAlmostEqual(z['M-C'],z['weight']-z['support'])
                self.assertAlmostEqual(sum(v for k,v in z.items() if k.startswith('type.')),1)
                for k in ('Mmax','Cmax','Omax'):
                    self.assertGreaterEqual(z[k],z['B'])
                    self.assertGreaterEqual(z['Jmax'],z[k])
                if 'Wmax' in z:
                    self.assertGreaterEqual(z['Wmax'],z['Mmax'])

if __name__=='__main__':
    unittest.main()
