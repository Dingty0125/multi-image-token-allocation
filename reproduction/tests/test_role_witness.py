"""Verify mixed placement with a separate dense matrix calculation."""
from fractions import Fraction as F
from itertools import product
import unittest
from analysis import role_witness as w


class EndpointTests(unittest.TestCase):
    def test_small_dense_attention(self):
        for K in (4,7,11):
            for k,s,mode in product(range(1,K),range(1,K),"PVDQ"):
                ids="A"+"x"*k+"BC"+"y"*(K-k)+"D?"
                weight=[{"x":F(s,k),"y":F(K-s,K-k)}.get(t,F(1)) for t in ids]
                att=[]
                for i,role in enumerate(ids):
                    row=[F(0)]*len(ids)
                    for j in range(i+1):
                        keep=(role=="?" or mode=="P" or
                              (mode=="V" and role in "xy") or
                              (mode=="D" and role in "ABCD"))
                        row[j]=weight[j] if keep else F(1)
                    att.append([v/sum(row) for v in row])
                def read(role,gate):
                    return (K+5)*sum(att[-1][i]*(att[i][0] if gate else 1)
                                    for i,t in enumerate(ids) if t==role)
                self.assertEqual(w.states(k,s,K,mode),(read("x",True),read("x",False),read("B",True)))

    def test_mixed_masks(self):
        for args in ((3,1,2),(8,4,7),(17,2,3),(100,9,99),(288,144,252)):
            scores,bits=w.witness(*args,simple=args[0]==288)
            for mode in "PVDQ":
                a,b=(scores[k][mode] for k in ("visual","other"))
                self.assertEqual([a[i]==b[i] for i in range(4)],
                                 [True,mode in "PQ",mode in "PQ",True])
                if mode in "VD":
                    self.assertEqual(a[1]-b[1],b[2]-a[2])
                    self.assertLess(a[1]*b[1],0)
                    self.assertLess(a[2]*b[2],0)
            self.assertEqual(bits["other"]["Q"],bits["visual"]["D"])
            self.assertEqual(bits["visual"]["P"],bits["other"]["D"])


if __name__=="__main__":unittest.main()
