"""Exact tests for scalar attention. Uses only the standard library."""
from fractions import Fraction as F
import itertools
import unittest
from controls.curves import Head,example,splits


def rank(rows):
    table = [list(map(F,row)) for row in rows]
    r = 0
    for col in range(len(table[0]) if table else 0):
        k = next((i for i in range(r,len(table)) if table[i][col]),None)
        if k is None:
            continue
        table[r],table[k]=table[k],table[r]
        for j in range(r+1,len(table)):
            if table[j][col]:
                scale = table[j][col]/table[r][col]
                table[j] = [y-scale*x for x,y in zip(table[r],table[j])]
        r += 1
    return r


class TestCurves(unittest.TestCase):
    def test_two_worlds(self):
        self.assertEqual(example()[1],((-3,1,5,9),(1,-3,-7,-11)))
        for width in range(2,15):
            head = Head([1]*width,[1]*width)
            for a,b in [(2,-5), (F(-1,3),F(2,7))]:
                left,right = example(width,a,b)
                self.assertEqual(head.forward(left,width,width),head.forward(right,width,width))
                for i,j in splits(width):
                    self.assertEqual(head.forward(left,i,j),a*i+b)
                    self.assertEqual(head.forward(right,i,j),a*i+b)
                    if i and j:
                        for m in list(range(1,width))+[F(1,3)]:
                            alpha,beta = F(m,i),F(width-m,j)
                            self.assertEqual(head.forward(left,i,j,alpha,beta), a*m+b)
                            self.assertEqual(head.forward(right,i,j,alpha,beta), a*i+b)

    def test_all_visibility_patterns(self):
        # Brute-force rank tests in the original value coordinates.
        head = Head([2,5],[3,4],extra_mass=7,extra_sum=-11)
        vals = ((4,-5), (F(1,2),8))
        def coeff(i,j,a=1,b=1):
            return [a*2*(i>=1),a*5*(i>=2),b*3*(j>=1),b*4*(j>=2)]
        edges = [e for e in itertools.product(range(3),repeat=2) if e!=(0,0)]
        for flags in itertools.product((0,1),repeat=len(edges)):
            obs = [(i,j,head.forward(vals,i,j)) for (i,j),z in zip(edges,flags) if z]
            mat = [coeff(i,j) for i,j,_ in obs]
            fit = head.fit(obs)
            dim = rank(mat)
            self.assertEqual(4-dim,fit.free)
            offsets = [2*k-3 for k in range(fit.free)]
            compatible = fit.values(offsets)
            for i,j,p in obs:
                self.assertEqual(p,head.forward(compatible,i,j))
            for i,j in edges:
                x,terms = fit.output(i,j,2,3)
                extra = rank(mat+[coeff(i,j,2,3)])-dim
                self.assertEqual(bool(terms),bool(extra))
                self.assertEqual(x+sum(t*offsets[k] for k,t in terms.items()),
                                 head.forward(compatible,i,j,2,3))

    def test_budgets(self):
        for ell,b in itertools.product(range(1,9),range(1,5)):
            width = b*ell
            head = Head(range(1,width+1),range(width,0,-1))
            obs = [(i,j,0) for k in range(ell,width+1,ell) for i,j in splits(k)]
            fit = head.fit(obs)
            self.assertEqual(fit.free,ell-1)
            for i,j,v in obs:
                _,coefs = fit.output(i,j,2,1)
                self.assertEqual(bool(coefs),i%ell!=0)
            if width>=2:
                obs = [(i,j,0) for k in (width-1,width) for i,j in splits(k)]
                self.assertEqual(head.fit(obs).free,0)
        head = Head([1]*384,[1]*384)
        fit = head.fit((i,j,0) for t in (96,192,288,384) for i,j in splits(t))
        self.assertEqual(fit.free,95)
        _,m = fit.output(144,144,F(7,4),F(1,4))
        _,c = fit.output(252,36,F(4,7),F(4,1))
        self.assertTrue(len(c)==len(m)==1 and m.keys().isdisjoint(c.keys()))

    def test_invalid_data(self):
        head = Head([1],[1])
        bad = [[(1,0,1),(1,0,2)], [(1,0,2),(0,1,2),(1,1,3)]]
        for observations in bad:
            with self.assertRaises(ValueError):
                head.fit(observations)
        for i,j in [(0,0),(0,2),(-1,1)]:
            with self.assertRaises(ValueError):
                head.fit([(i,j,1)])
        with self.assertRaises(ValueError):
            Head([1,0],[1])
        with self.assertRaises(ValueError):
            head.fit([]).values([1])

if __name__=='__main__':
    unittest.main()
