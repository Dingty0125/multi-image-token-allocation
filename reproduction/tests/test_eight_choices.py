"""Eight-setting comparisons including ties, changes of membership and small laws."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import unittest
from analysis import eight_choices as z


class Math(unittest.TestCase):
    def test_regrading(self):
        for y in product(range(2),repeat=8):
            old=tuple(y)
            for mask in (tuple([0]*8), (1,0,0,0,0,1,0,1), (0,1,0,0,1,0,1,1)):
                result=z.limits(old,mask)
                ways=[[0,1] if flag else [a] for flag,a in zip(mask,y,strict=True)]
                for level,arm in z.PRIMARY:
                    def score(x):
                        a=x[5]-x[int(arm,2)]
                        g=int(x[7]>x[0])
                        return a*dict(all=1,gains=g,triple=1+2*g)[level]
                    values=[score(x) for x in product(*ways)]
                    self.assertEqual(result[arm+"."+level],(score(old),min(values),max(values)))

    def test_envelope_ties(self):
        data=dict(a=(10,0),b=(8,2),c=(7,3),d=(8,2),e=(7,1))
        self.assertEqual(z.leaders(data),{"a":["1","2"],"b":["2","2"],
                                         "c":["2",None],"d":["2","2"]})
        self.assertEqual(z.leaders(dict(a=(0,1),b=(0,2))),{"a":["1","1"],"b":["1",None]})
        self.assertEqual(z.leaders(dict(a=(2,1),b=(5,1))),{"b":["1",None]})

    def test_tied_maximal_gain(self):
        def test_vectors(t,o):
            y=(0,0,0,0,0,t,0,o)
            return z.limits(y,(0,)*8)
        def combined(*cases):
            s={k:tuple(map(sum,zip(*(a[k] for a in cases),strict=True))) for k in cases[0]}
            parts={"toy":(dict(pairs=1,requests=len(cases)),[s])}
            return z.combine(parts,["toy"])["envelope"]
        # On a gain 101 and 111 both succeed. On a double miss only 101 does.
        self.assertEqual(combined(test_vectors(1,1),test_vectors(1,0)),{"101":["1",None]})
        self.assertEqual(combined(test_vectors(1,1)),{"101":["1",None],"111":["1",None]})
        self.assertEqual(combined(test_vectors(1,0)),{"101":["1",None]})
        self.assertTrue(all(t==["1",None] for t in combined(test_vectors(0,0)).values()))

    def test_family(self):
        for groups in (((0,-1,2),(0,0,2)),((2,2),(0,2,3)),((0,),(1,1,1))):
            direct=Counter(map(sum,product(*(u for u in groups for _ in u))))
            s=sum(sum(u) for u in groups)
            record=z.simultaneous([Counter(u) for u in groups],[s,-5,15])
            radius=record["radius"]
            self.assertFalse(record["stable"])
            for name,bound in [("below",radius-1),("through",radius)]:
                self.assertEqual(record[name],sum(k for v,k in direct.items() if abs(v-s)<=bound))
            self.assertTrue(120*record["below"]<119*record["total"]<=120*record["through"])
        self.assertTrue(z.simultaneous([Counter({1:12})],[12,1,12])["stable"])
        self.assertFalse(z.simultaneous([Counter({1:12})],[12,0,12])["stable"])

    def test_earlier_panels(self):
        two=z.load(z.ROOT,"factor/fxtext7","text",226)
        u=z.load(z.ROOT,"hint/hteval7","hint",174)[::4]
        parts={k:z.tabulate(v,k) for k,v in [("two",two),("U",u)]}
        d=z.combine(parts,["two","U"])
        self.assertEqual(d["meta"]["requests"],2504)
        self.assertEqual(d["gains"][0],304)
        self.assertEqual(d["arms"]["101"]["kept"][0],271)
        self.assertEqual(d["arms"]["101"]["hits"][0],1926)
        self.assertEqual(d["arms"]["111"]["triple"],[100,21,174])
        self.assertEqual(d["envelope"],{"101":["1","199/33"],"111":["199/33",None]})
        for v in d["arms"].values():
            for k in (*z.LEVELS,"add","miss","other","hits","kept"):
                s,a,b=v[k]
                self.assertTrue(a<=s<=b)


if __name__=="__main__":
    unittest.main()
