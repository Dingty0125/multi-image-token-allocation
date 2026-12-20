"""A constant bootstrap family must not pass an interval-based order test."""
from unittest.mock import patch
import unittest
try:
    import numpy as np
    from analysis import panels, finite_controls as menus, strength
except ModuleNotFoundError as exc:
    if exc.name != 'numpy':
        raise
    np = None


@unittest.skipIf(np is None, 'requires NumPy')
class ConstantFamily(unittest.TestCase):
    def test_mixed(self):
        table = np.array([[.25, x] for x in (0., 1., .25, .5, 1.)])
        out = panels.intervals(table.mean(axis=0), table, ['a', 'b'])
        self.assertGreater(out['critical'], 0.)
        self.assertEqual(out['scores']['a'], {'est': .25, 'se': 0.})
        self.assertLess(out['scores']['b']['sim_lo'], out['scores']['b']['sim_hi'])

    def test_no_variation(self):
        point = np.array([.1, .2, 0., -1.])
        table = np.tile(point, (10000, 1))
        names = list('abcd')
        out = panels.intervals(point, table, names)
        self.assertIsNone(out['critical'])
        self.assertEqual(out['draws'], 10000)
        for k, x in zip(names, point, strict=True):
            self.assertEqual(out['scores'][k], {'est': float(x), 'se': 0.})

    def test_controls(self):
        for correct in (0, 1):
            rows = [dict(group=i//8, slot=i%2, score=[correct]*75,
                         cap=[0]*75, any_tie=[0]*75) for i in range(16)]
            src = dict(name='skytrain3', groups=2, examples=rows, columns=strength.columns())
            with patch.object(menus, 'sources', return_value=[(src,)]):
                result = menus.family('score', 3)
            stats = result['joint']
            self.assertIsNone(stats['critical'])
            self.assertEqual(len(stats['scores']), 30)
            for rec in stats['scores'].values():
                self.assertEqual(rec, dict(est=0., se=0., flag_min=0., flag_max=0.))
            self.assertEqual(len(result['tests']), 2)
            for checks in result['tests'].values():
                self.assertFalse(any(checks.values()))


if __name__ == '__main__':
    unittest.main()
