"""Independently compute the feasible event indicators for all 3^8 missing-grade profiles."""
import unittest
from itertools import product
from analysis import recovery as r

FORWARD=(0,0,1,1,0,1,0,1)
REVERSE=(0,1,0,1,0,0,1,1)


def intersection(mask,target):
    active=[(x,y) for x,y in zip(mask,target,strict=True) if y is not None]
    return int(all(x==y for x,y in active)),int(all(x in (-1,y) for x,y in active))


def difference(plus,minus):
    return plus[0]-minus[1],plus[1]-minus[0]


class RecoveryTests(unittest.TestCase):
    def test_worst_counts(self):
        for status in product(range(-1,2),repeat=8):
            x=dict(zip(r.EVENTS,r.extrema(status),strict=True))
            for prefix,keep in [('g.',set(range(8))),('',{1,2,5,6})]:
                def ev(v):
                    return intersection(status,[v[i] if i in keep else None for i in range(8)])
                self.assertEqual(x[prefix+'forward'],ev(FORWARD))
                self.assertEqual(x[prefix+'backward'],ev(REVERSE))
                self.assertEqual(x[prefix+'net'],difference(ev(FORWARD),ev(REVERSE)))
            self.assertEqual(x['both_gain'],intersection(status,(0,None,None,1)*2))
            for width,g in zip(('96','384'),(status[:4],status[4:]),strict=True):
                self.assertEqual(x[width+'.gain'],intersection(g,(0,None,None,1)))
                pos=intersection(g,(0,1,0,1))
                neg=intersection(g,(0,0,1,1))
                self.assertEqual(x[width+'.M_only'],pos)
                self.assertEqual(x[width+'.C_only'],neg)
                self.assertEqual(x[width+'.net'],difference(pos,neg))

    def test_witness(self):
        self.assertEqual(r.endpoints(FORWARD)[-1],1)
        self.assertEqual(r.endpoints(REVERSE)[-1],-1)
        for i in range(8):
            x=list(FORWARD)
            x[i]=1-x[i]
            self.assertEqual(r.endpoints(x)[-1],0)

    def test_report(self):
        for model,forward,replayed,net,recovered,same in [('3',55,35,438,140,11),('7',10,5,143,-20,0)]:
            x=r.make(model)['score']['fixed']
            self.assertEqual(x['original']['events']['g.forward']['observed'],forward)
            self.assertEqual(x['original']['events']['g.backward']['observed'],0)
            self.assertEqual(x['overlap']['g.forward.clear']['both'],replayed)
            self.assertEqual(x['same_output']['g.forward']['n'],same)
            high=x['original']['endpoints']['384']
            self.assertEqual(high['net'],net)
            self.assertEqual(high['strata']['gain']['net'],recovered)
            self.assertEqual(high['net'],sum(v['M']-v['C'] for v in high['strata'].values()))
            self.assertEqual(x['original']['endpoints']['384'],r.make(model)['score']['native']['original']['endpoints']['384'])
