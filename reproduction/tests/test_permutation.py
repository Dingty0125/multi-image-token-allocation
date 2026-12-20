"""An elementary check of the laws and the sharp conditional bound."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import unittest
from analysis.permutation import (by_stratum,check,checked_swap,move_scores,
                                  partition_minimum,read,source)
from analysis.retrieval import KEYS,real_slots,profile

class TestPermutation(unittest.TestCase):
    def test_matching(self):
        doc=read()
        decisions=checked_swap(doc['swap'])
        self.assertEqual(profile(decisions),profile(real_slots()))
        changes,records=check(doc)
        self.assertEqual(changes,188)
        self.assertEqual(len(records),12)
        self.assertTrue(all(x['tied_high']<0<x['before_low'] for x in records))
        self.assertTrue(all(x['common_high']<0<x['component_slot_low']
                        for x in records if x['weight']=='component'))
        self.assertTrue(any(x['component_slot_low']<0 for x in records if x['weight']=='row'))

    def test_bad_permutations(self):
        rows,ids,groups,strata=source()
        a=list(range(len(rows)))
        a[0]=a[1]
        with self.assertRaises(ValueError):
            checked_swap(a)
        a[0],a[1]=1,0
        j=next(k for k,v in enumerate(strata) if v!=strata[0] and k>1)
        a[0],a[1],a[j]=j,1,0
        with self.assertRaises(ValueError):
            checked_swap(a)
        real=real_slots()
        self.assertEqual(move_scores(real),list(range(len(rows))))
        counts=Counter(ids)
        k=next(i for i,g in enumerate(ids) if counts[g]>1)
        real[k]=1-real[k]
        with self.assertRaises(ValueError):
            move_scores(real)
        with self.assertRaises(ValueError):
            check(dict(swap=read()['swap'],menu=[0]*len(counts)))
        self.assertGreater(by_stratum((1,1,2),'C-M',unit='size'),0)

    def test_exact_counts(self):
        weights=[F(1,6),F(1,3),F(1,4),F(1,4)]
        strata=(0,0,1,1)
        for values in product(((F(0),F(1)),(F(1),F(0)),(F(1,3),F(1,3))),repeat=4):
            answer={}
            for flags in product((0,1),repeat=4):
                c=(sum(flags[:2]),sum(flags[2:]))
                v=sum(t[e]*w for e,t,w in zip(flags,values,weights))
                answer[c]=min(answer.get(c,F(1)),v)
            for flags in product((0,1),repeat=4):
                minimum=partition_minimum(values,weights,flags,strata)
                self.assertEqual(minimum,answer[sum(flags[:2]),sum(flags[2:])])

if __name__=='__main__':
    unittest.main()
