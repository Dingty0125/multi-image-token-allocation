import math
import random
import unittest
from controls import four_conditions, key_offsets, mask_slice

def attend(logits, values):
    weights = [math.exp(v-max(logits)) for v in logits]
    return math.fsum(a*b for a,b in zip(weights,values))/math.fsum(weights)

class TestWeightControl(unittest.TestCase):
    def test_shape(self):
        r = random.Random(261216)
        for _ in range(101):
            n = r.randint(2,7)
            sources = [-1] + list(range(n)) + [r.randrange(-1,n) for i in range(19)]
            r.shuffle(sources)
            shape = [10.0**r.randint(-150,150) for k in sources]
            totals = list(range(n))
            x = key_offsets(sources,totals,shape=shape)
            for i in range(n):
                q = [v for j,v in zip(sources,x) if j==i]
                self.assertAlmostEqual(math.fsum(map(math.exp,q)), totals[i], places=10)
            for j,i in enumerate(sources):
                if i==-1: self.assertEqual(x[j],0.0)

    def test_repeated_keys(self):
        rng = random.Random(51)
        for _ in range(100):
            counts = [rng.randrange(1,8) for k in range(4)]
            logits = [rng.uniform(-10,10) for k in range(5)]
            values = [rng.uniform(-10,10) for k in range(5)]
            repeats = counts + [1]
            x = key_offsets((0,1,2,3,-1),counts)
            copy = lambda a: [v for n,v in zip(repeats,a) for _ in range(n)]
            self.assertAlmostEqual(attend(copy(logits),copy(values)),
                attend([a+b for a,b in zip(logits,x)],values),places=11)

    def test_corners(self):
        conditions = four_conditions((144,144),(252,36))
        for k,(counts,nominal) in conditions.items():
            ids = [-1]+[0]*counts[0]+[-1,-1]+[1]*counts[1]+[-1]
            z = key_offsets(ids,nominal)
            if k in ('O','B'):
                self.assertEqual(set(z),{0.0})
            for j in (0,1):
                self.assertAlmostEqual(math.exp(z[ids.index(j)]),nominal[j]/counts[j])

    def test_causality(self):
        z = key_offsets([-1,0,0,1,-1],[3,0])
        full = mask_slice(z,start=5,first_query=0,stop=8)
        self.assertEqual(full[4][3],0.0)
        self.assertEqual(full[5][3],-math.inf)
        self.assertAlmostEqual(full[7][1],math.log(1.5))
        self.assertEqual(full[7][7],0.0)
        self.assertEqual(full[5][6],-math.inf)
        self.assertEqual(full[-1:],mask_slice(z,start=5,first_query=7,stop=8))

    def test_bad_inputs(self):
        for s,t in [([0],[1,2]),([-2,0],[1]),([0,1],[2,-1]),([0,1],[0,0]),([1],[float('nan')])]:
            with self.assertRaises(ValueError):key_offsets(s,t)
        for a,b in [((1,3),(2,1)),((1,3),(4,0)),((.5,3.5),(3,1))]:
            with self.assertRaises(ValueError):four_conditions(a,b)
        self.assertEqual(key_offsets([1,-1],[0,1]),(0.,0.))
        with self.assertRaises(ValueError):key_offsets([0],[1],shape=[0.0])

if __name__=='__main__':unittest.main()
