"""Check individual cutoffs by enumerating assignments for two independent groups."""
from itertools import product
import unittest
import numpy as np
from analysis import onset_rules as r


class Local(unittest.TestCase):
    def test_grouping(self):
        panel,pair,target,request=r.grouping(16)
        self.assertEqual(target.tolist(),[0,1,1,0]*2+[2,3,3,2]*2)
        for ids,k in zip((panel,pair,target,request),(1,2,4,16),strict=True):
            self.assertEqual(len(set(ids)),k)

    def test_independent(self):
        gen=np.random.default_rng(68161)
        grades=gen.integers(0,11,(8,2,4))
        grades[:,1,::3]=grades[:,0,::3]
        observed=r.evaluate(grades,np.zeros_like(grades,bool))
        self.assertEqual(observed["recorded"],observed["free"])
        values=[]
        for a,b in product(range(1,11),repeat=2):
            cutoff=np.array([a,b,b,a]*2)[:,None,None]
            bits=(grades>=cutoff).astype(int)
            values.append(r.v.terms(bits).sum(axis=0).tolist())
        for m,c in zip(r.v.NAMES,zip(*values,strict=True),strict=True):
            self.assertEqual([min(c),max(c)],observed["recorded"]["target"][m])

    def test_worst(self):
        z=r.analyze()
        d=z["mheval7"]["free"]["request"]
        self.assertEqual([d["P"][1],d["Q"][0],d["change"][0]],[-19,2,36])
        x=z["mheval3"]
        self.assertEqual(x["recorded"]["pair"]["P"][1],15)
        self.assertEqual(x["free"]["request"]["change"][0],27)


if __name__=="__main__":
    unittest.main()
