"""The short numeric walkthrough should agree with small hand-built cases."""
from fractions import Fraction as F
import unittest

from extra_example import ACTIONS, document_values, receipt_units, sources


class Walkthrough(unittest.TestCase):
    def test_one_common_gain(self):
        low = dict(U0=0, V1=1, U1=0, V0=1, copyU1=1, copyV0=0,
                   F0=1, F1=0, UU0=0, VV0=0, UU1=0, VV1=1)
        high = dict(low, U1=1, V0=0, copyU1=1, copyV0=1,
                    F0=0, F1=1, UU0=1, VV1=0)
        self.assertEqual(receipt_units({96: low, 384: high}), [1, 1, 1, 1, 1, 3, 2, 1])
        high['V1'] = 0
        self.assertEqual(receipt_units({96: low, 384: high}), [1, 0, 0, 1, 1, 0, 0, 0])
        low['U0'] = 1
        self.assertEqual(receipt_units({96: low, 384: high}), [0] * 8)

    def test_identical_sources(self):
        # U0 is shared. Every other score must follow the predicted slot.
        names = ['384.0.U0'] + [f'384.{side}.{tag}' for side in range(2)
                               for tag in ('copyU0', 'hidecopyU0', 'F0', 'U1', 'V0', 'copyV0')]

        def make(bits, flagged=None):
            values = [[0] * len(names) for _ in range(4)]
            for tag, bit in zip(['0.U0', '1.copyU0', '1.hidecopyU0', '1.F0'], bits, strict=True):
                values[0][names.index('384.' + tag)] = int(bit)
            if flagged:
                values[1][names.index('384.1.' + flagged)] = 1
            values[3][names.index('384.1.copyU0')] = 11
            return {'values': values, 'slot': 1}

        rows = [make('0100'), make('1011', 'hidecopyU0'), make('0101', 'F0'),
                make('1101')] + [make('0000')] * 1484
        stats, joint = sources(dict(columns=names, fields=['score', 'tie', 'cap', 'text'],
                                    groups=186, examples=rows), 'score')
        self.assertEqual([joint[t] for t in ('0100', '1011', '0101', '1101')], [1]*4)
        self.assertEqual([stats[k] for k in ('U', 'A', 'D', 'F', 'reversed')], [2, 3, 1, 3, 0])
        self.assertEqual((stats['net'], stats['lo'], stats['hi']), (0, 0, 2))
        self.assertEqual((stats['clear_changes'], stats['text_changes']), (3, 1488))

    def test_average_before_oracle(self):
        # Each reuse option matches one reference only. Picking separately
        # would yield 1 instead of 1/2 for the best allowed reuse action.
        options = {'U8': (0, 0), 'U14': (1, 0), 'V14': (1, .5), 'X14': (0, 1),
                   'Hard16': (1, 1)}
        responses = [[[v] for v in options.get(k, (0, 0))] for k in ACTIONS]
        q = F(1, 4)
        self.assertEqual(document_values(responses, 2), (3*q, q, q, -q, q, -q, 3*q, q))
        responses[ACTIONS.index('U4')] = [[1], [1]]
        self.assertEqual(document_values(responses, 2), (3*q, q, q, -q, -q, -3*q, 3*q, 0))
        with self.assertRaises(ValueError):
            document_values(responses[:-1], 2)
        with self.assertRaises(AssertionError):
            document_values(responses, 1)


if __name__ == '__main__':
    unittest.main()
