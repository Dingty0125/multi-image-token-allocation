from fractions import Fraction
import unittest

from controls.curves import Head
from controls.four_widths import baseline, fast, layout
from controls.sweep_cost import costs
from controls.sweep_width import checks, designs, predicts, sweep


class AdditionalWidths(unittest.TestCase):
    def test_full_graph(self):
        for h in [1,2,3,4,5,7,8,12]:
            report=checks(h)
            self.assertEqual(report['two_sources']['smallest'],8*h+1)

    def test_cost_subsets(self):
        for h in [1,2,3,5,12]:
            self.assertEqual(costs(h,False),10*h)
            self.assertEqual(costs(h,True,True),26*h)
            self.assertEqual(costs(h,True),18*h+5)

    def test_numerical_recovery(self):
        for h in [1,3,12]:
            n=32*h
            head=Head([1+i%5 for i in range(n)],[1+j%13 for j in range(n)],7,-2)
            x=tuple(Fraction(i%7-3,i+1) for i in range(n))
            y=tuple(Fraction(j%11-4,j+3) for j in range(n))
            value=fast(head,(x,y))
            first=[(i,k,value(i,k)) for i,k in baseline(h)]
            for pairs in list(designs(h).values())+[sweep(h,8*h+1,True)]:
                fit=head.fit(first+[(i,k,value(i,k)) for i,k in pairs])
                for j in range(1,5):
                    for name in ['M','C']:
                        setting=layout(h,j)[name]
                        y0,params=fit.output(*setting)
                        self.assertFalse(params)
                        self.assertEqual(y0,head.forward((x,y),*setting))

    def test_bad_width(self):
        for w in [0,-3,769,7.2,True]:
            with self.assertRaises(ValueError):
                predicts(12,w)
            with self.assertRaises(ValueError):
                sweep(12,w)

