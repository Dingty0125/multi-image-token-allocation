from collections import defaultdict
from itertools import permutations,product
import unittest
from controls.turnover import by_slot,compare,limits,metrics


class TurnoverChecks(unittest.TestCase):
    def test_bounds(self):
        # A common relabeling makes the first list the identity. All second lists remain.
        for n in range(1,7):
            possible=defaultdict(set)
            for y in permutations(range(n)):
                sets=[set(y[:i]) for i in range(n+1)]
                distances=[i-len(set(range(i))&sets[i]) for i in range(n+1)]
                for a in range(n+1):
                    for b in range(a,n+1):
                        m=len(set(range(a))&sets[b])
                        for t,v in enumerate(distances):
                            possible[a,b,m,t].add(v)
            for row,values in possible.items():
                l,r=limits(n,*row)
                self.assertEqual(set(range(l,r+1)),values)
            for a in range(n+1):
                for b in range(a,n+1):
                    for m in range(max(0,a+b-n),a+1):
                        self.assertIn((a,b,m,0),possible)

    def test_aligned_priorities(self):
        for x,y in product(permutations(range(4)),repeat=2):
            a=compare(x,y)
            b=compare(y,x)
            d=metrics(2,a)
            e=metrics(2,b)
            self.assertEqual(by_slot(a),by_slot(b)[::-1])
            self.assertEqual(d['RA'],e['RB'])
            self.assertEqual(d['RB'],e['RA'])
            for k in set(d)-{'RA','RB'}:
                self.assertEqual(d[k],e[k])
        tie=compare([1]*4,[1]*4)
        self.assertEqual(by_slot(tie),(2,2))
        self.assertEqual(metrics(2,tie)['F'],2)
        self.assertEqual(metrics(2,tie)['R'],0)

    def test_hidden_rank_change(self):
        x=[8,7,6,1,5,4,3,2]
        y=[8,5,7,4,6,1,3,2]
        t=metrics(4,compare(x,y))
        self.assertEqual(t['E'],0)
        self.assertGreater(t['R'],0)
        with self.assertRaises(ValueError):
            limits(3,2,3,1,2)
        with self.assertRaises(ValueError):
            compare(x,x[:4])
        with self.assertRaises(ValueError):
            compare(x,[float('inf')]+y[1:])

if __name__=='__main__':
    unittest.main()
