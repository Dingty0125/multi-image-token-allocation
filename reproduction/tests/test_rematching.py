"""Small matching problems with no measured data."""
from fractions import Fraction as Q
from itertools import permutations
import unittest

from analysis import rematching as audit


def paired(codes):
    def arms(code):
        if code == '-':
            return (1, 0, 1, 1)
        i = int(code)
        return (0, i//2, i%2, 1)
    assert len(codes) <= 8
    return [(arms(x), arms(y)) for x, y in codes + ['--']*(8-len(codes))]


class CheckLink(unittest.TestCase):
    def test_levels(self):
        # All common gains lie on one side or the other in each block.
        a = paired(['12', '12', '12', '1-'])
        b = paired(['00', '00', '-2'])
        s = audit.examine([a, b])
        v = s['forward']
        self.assertEqual(v['matched'], 3)
        self.assertEqual((v['within'], v['pooled']), (3, Q(9, 5)))
        self.assertEqual(v['fixed_matches'], 3)
        self.assertEqual(v['within_residual'], 0)
        self.assertEqual(v['between'], Q(6, 5))
        self.assertEqual(v['rate_gap'], 1)
        self.assertEqual(s['full_rematching']['forward'], dict(pooled=1, within=Q(3,2)))
        self.assertEqual(s['direct_share_range'], [1, 1])

    def test_free_overlap(self):
        # Enumerate all high-width matchings on the six common gains.
        a = paired(['12', '13', '21', '00', '01', '12'])
        t = audit.examine([a])
        cases = a[:6]
        left, right = zip(*cases)
        f, v, u = [], [], []
        for p in permutations(right):
            matrix = audit.contingency(list(zip(left, p, strict=True)))
            f.append(matrix[1][2])
            v.append(matrix[2][1])
            u.append(f[-1]-v[-1])
        for key, counts in [('forward', f), ('reverse', v)]:
            x = t[key]
            self.assertEqual(x['within'], Q(sum(counts),len(counts)))
            self.assertEqual(x['limits'], [min(counts), max(counts)])
            self.assertEqual(x['cases_in_variable_groups'], 6)
        self.assertEqual(t['net_limits']['common'], [min(u),max(u)])
        rev = audit.examine([[(h,l) for l,h in a]])
        self.assertEqual(t['net'], -rev['net'])
        self.assertEqual(t['net_limits']['common'],
                         [-q for q in rev['net_limits']['common'][::-1]])
        self.assertEqual(t['direct_share'], rev['direct_share'])

    def test_empty(self):
        x = audit.examine([paired(['1-', '-2'])])
        self.assertIsNone(x['direct_share'])
        self.assertIsNone(x['direct_share_range'])
        self.assertIsNone(x['forward']['rate_gap'])
        self.assertEqual(x['net_limits']['common'], [0,0])
        self.assertEqual(x['forward']['within'], 0)
        self.assertEqual(x['full_rematching']['forward']['within'], Q(1,8))
        self.assertIsNone(audit.examine([paired(['12'])])['any_M']['rate_gap'])

    def test_inclusive_reversal(self):
        s = audit.examine([paired(['12','13','13','02','02','00'])])
        self.assertEqual(s['forward']['rate_gap'], -Q(1,3))
        self.assertEqual(s['also_C']['rate_gap'], Q(2,3))
        self.assertEqual(s['any_M']['rate_gap'], Q(1,3))
        for name in ('forward', 'also_C', 'any_M'):
            self.assertEqual(s[name]['pooled_residual'], s[name]['within_residual'])
