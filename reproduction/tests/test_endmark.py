"""Controlled checks of the shared suffix rule and frozen physical actions."""
from copy import deepcopy
import unittest
try:
    import numpy
except ModuleNotFoundError:
    numpy = None
if numpy is not None:
    from rerun import endmark as raw
    from analysis import endmark as e


@unittest.skipIf(numpy is None, 'Numerical analysis requires NumPy')
class PeriodTest(unittest.TestCase):

    def test_one_final_stop(self):
        self.assertEqual(raw.clean('  B.2.  '), 'b.2')
        self.assertEqual(raw.clean('A..'), 'a.')
        self.assertEqual(raw.clean(' A . '), 'a')
        self.assertEqual(raw.clean('test。 '), 'test。')
        self.assertEqual(raw.clean('.'), '')
        self.assertEqual(raw.clean('3.14'), '3.14')
        self.assertEqual(raw.clean('0, '), '0,')

    def test_grade_modes(self):
        self.assertEqual(raw.references([' . ', 'AA.', '97.5']), (['aa', '97.5'], [3, 2, 1]))
        self.assertEqual(raw.pair([], 'x'), [0., 0.])
        self.assertEqual(raw.pair(['xy'], 'x'), [.5, .5])
        self.assertEqual(raw.pair(['xy'], ''), [0., 0.])
        self.assertEqual(raw.pair(['none'], raw.clean('None.')), [0., 1.])

    def test_one_call_two_keys(self):
        z = e.Counter()
        v = [[.5,.5,3,0,0,1,0,0], [1.,1.,3,0,0,1,0,0]]
        e.update(v, [1,0,0,[[1.,1.], [1.,1.]]], [[1,0,0], [1,1,0]], z)
        self.assertEqual((z['terminal'], z['calls'], z['grades'], z['gained']), (1,1,2,1))
        self.assertEqual(z['lost'], 0)
        self.assertEqual(v[0], v[1])
        self.assertEqual(v[0][2:], [3,0,0,1,0,0])

    def test_reject_unsupported_changes(self):
        v = [[1.,1.,3,0,0,0,0,0]]
        for proposed in ([0,0,0,[[0,0]]], [0,1,0,[[0,1]]], [1,0,0,[[.25,.25]]],
                         [1,0,1,[[0,1]]], [1,1,0,[[1,1]]], [False,0,0,[[1,1]]]):
            with self.assertRaises(AssertionError):
                e.update(deepcopy(v), proposed, [[1,0,0]], e.Counter())
        with self.assertRaises(AssertionError):
            e.update(deepcopy(v), [1,0,0,[[1.,1.]]], [[1,1,1]], e.Counter())

    def test_identity_and_lost_credit(self):
        rec = [[1.,1.,3,0,0,1,0,0]]
        c = e.Counter()
        e.update(rec, [1,1,0,[[0.,1.]]], [[1,1,0]], c)
        self.assertEqual((c['lost'], c['new_reserved']), (1, 1))
        with self.assertRaises(AssertionError):
            e.replace('double', [], dict(schema=1, panel='double', order='x', data=[]))
