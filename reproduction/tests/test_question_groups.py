"""Exact integration of random text blocks, ties and residual groups."""
from fractions import Fraction as F
from itertools import permutations, combinations
from math import factorial
import unittest

from analysis import question_groups as q


def brute(strings):
    n = len(strings)
    assert 1 <= n <= 7
    w = {(a,b): F(len(q.grams(x)&q.grams(y)), len(q.grams(x)|q.grams(y)) or 1)
         for a,x in enumerate(strings) for b,y in enumerate(strings)}
    out = {k:[[F(0)]*n for _ in range(n)] for k in q.LAWS}
    missed = [0]*n
    for seq in permutations(range(n)):
        choices = [()]
        if n >= 4:
            i, j, k, h = seq[:4]
            choices = [((i,j),(h,k)), ((i,h),(j,k)), ((i,k),(j,h))]
        if n % 4 >= 2:
            r = n//4*4
            choices = [t+((seq[r],seq[r+1]),) for t in choices]
        if n % 2:
            missed[seq[-1]] += 1
        scores = [sum(w[e] for e in a) for a in choices]
        for key, mat in out.items():
            allowed = dict(Near=[max(scores)], Far=[min(scores)], Uniform=scores)[key]
            valid = [x for x,s in zip(choices, scores, strict=True) if s in allowed]
            for choice in valid:
                for i,j in choice:
                    mat[i][j] += F(1, len(valid)*factorial(n))
                    mat[j][i] += F(1, len(valid)*factorial(n))
    return out, [F(x,factorial(n)) for x in missed]


class TestSpelling(unittest.TestCase):
    def test_grams(self):
        self.assertEqual(q.grams('!'), set())
        self.assertEqual(q.grams(' ß'), {'ss'})
        self.assertEqual(q.grams('  X...海??? '), {'x 海'})
        self.assertEqual(q.grams('A_A_A'), {'a a',' a '})
        self.assertEqual(q.grams('A12  BB'), {'a12','12 ','2 b',' bb'})
        self.assertEqual(q.encode(['','!','A','a?']), [[0,0],[0,1],[0,1],[0,1],[0,1],[1,1]])

    def test_ties(self):
        for strings in (['!']*4, ['abc','a','b','c'], ['a','a','a','b']):
            p = q.plan(4, q.encode(strings))
            self.assertFalse(p['varied'])
            self.assertEqual(p['tied']['Far'], [0,0,1])
        z = q.plan(4, q.encode(['a','a','b','b']))
        self.assertEqual(z['tied'], {'Near':[1,0,0], 'Far':[0,1,0]})
        self.assertEqual(z['numerators']['Near'][0][1], z['denominator'])
        self.assertEqual(z['numerators']['Far'][0][3]*2, z['denominator'])

    def test_brute(self):
        for n in range(1,8):
            s = ['abc','xyz','A_B','abc!','xyZ.', 'xyzab', 'xy : ab'][:n]
            out,solo = brute(s)
            p = q.plan(n, q.encode(s))
            for k,mat in out.items():
                for i in range(n):
                    self.assertEqual(solo[i]*p['denominator'], p['singleton'])
                    for j in range(n):
                        self.assertEqual(mat[i][j]*p['denominator'], p['numerators'][k][i][j])

    def test_relabel(self):
        s = ['abc','xyz','a','ABC!','xyZ.', 'xyzab', 'a', 'xy', 'bcabc','a:b']
        seq = [7,8,4,2,0,3,6,9,5,1]
        a = q.plan(len(s), q.encode(s))
        b = q.plan(len(s), q.encode([s[i] for i in seq]))
        self.assertEqual(a['denominator'], b['denominator'])
        for k,x in a['numerators'].items():
            self.assertEqual([[x[i][j] for j in seq] for i in seq], b['numerators'][k])

    def test_errors(self):
        for n,v in ((0,[]),(2,[]),(2,[[3,1]]),(2,[[-1,0]]),(2,[[3.2,5]])):
            with self.assertRaises(ValueError):
                q.plan(n,v)


if __name__ == '__main__':
    unittest.main()
