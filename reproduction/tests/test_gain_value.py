"""Exhaust binary grading sets, then check the measured decision thresholds."""
from fractions import Fraction
from itertools import product
import unittest
from analysis import gain_value as a


class GainValue(unittest.TestCase):
    def test_attainment(self):
        points=list(product((-1,0,1),(0,1)))
        checked=0
        for mask in range(1,1<<len(points)):
            feasible=[p for j,p in enumerate(points) if mask & (1<<j)]
            bounds=a.limits(iter(feasible))
            for d,term in bounds:
                self.assertTrue(any(d==x and term==x*m for x,m in feasible))
            for w in (1,Fraction(36,29),2,Fraction(53,21),3,100):
                scores=[d*(w if g else 1) for d,g in feasible]
                self.assertEqual([k+(w-1)*j for k,j in bounds],[min(scores),max(scores)])
            checked+=1
        self.assertEqual(checked,63)

    def test_preconditions(self):
        for case in ([],[(2,1)],[(0,2)],[(1,0),(-0.5,1)]):
            with self.assertRaises(ValueError):a.limits(case)
        with self.assertRaises(ValueError):a.weighted({},0)

    def test_recorded(self):
        p=a.analyze()
        s=p["evaluation"]
        self.assertEqual(s["observed"],[14,-58])
        self.assertEqual(s["low"],[-40,-76])
        self.assertEqual(s["high"],[64,-42])
        self.assertEqual(sum(s["support"].values()),3132)
        self.assertEqual(p["tie"],{"observed":"36/29","high":"53/21"})
        self.assertEqual(p["examples"]["2"],dict(observed="-44",low="-116",high="22"))
        self.assertEqual(p["examples"]["3"],dict(observed="-102",low="-192",high="-20"))
        self.assertEqual(a.weighted(s,"53/21")["high"],"0")


if __name__=="__main__":
    unittest.main()
