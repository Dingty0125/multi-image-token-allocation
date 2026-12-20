from collections import Counter
from itertools import combinations,product
from pathlib import Path
import gzip
import json
import unittest

from analysis import signed_gain


def projections(rows,order):
    return [Counter(tuple(row[i] for i in indices) for row in rows)
            for indices in combinations(range(4),order)]


def gains(rows):
    # Witness arrays index bits in the order B, O, M, C.
    c=Counter((m,v) for b,o,m,v in rows if (b,o)==(0,1))
    return [c[t] for t in product((0,1),repeat=2)]


class CountChecks(unittest.TestCase):
    def test_parity(self):
        even,odd=([t for t in product((0,1),repeat=4) if sum(t)%2==j] for j in range(2))
        for k in [1,2,3]:self.assertEqual(projections(even,k),projections(odd,k))
        self.assertEqual(gains(even),[0,1,1,0])
        self.assertEqual(gains(odd),[1,0,0,1])

    def test_ratio_mixture(self):
        from fractions import Fraction as F
        from recovery_audit import audit
        left=[(0,.5,0,1),(0,.5,0,.5)]
        right=[left[0],(0,0,0,0)]
        def ratio(rows,f):
            p=audit([('g',str(i),1,*map(f,a)) for i,a in enumerate(rows)])['levels']['1']
            return F(p['on_gains'])/F(p['strata']['gain']['mass'])
        for t in [.5,1.]:
            step=lambda v:int(v>=t)
            self.assertEqual(ratio(left,step),ratio(right,step))
        self.assertEqual(ratio(right,float)-ratio(left,float),F(-1,6))

    def test_placements(self):
        root=Path(__file__).resolve().parents[1]/'data'
        witness=json.loads(gzip.decompress((root/'switches'/'signed-gain.json.gz').read_bytes()))
        src=json.loads(gzip.decompress((root/'receipts'/'rktrain7.json.gz').read_bytes()))
        rate=src['rates'].index('n4')
        def row(v):
            return tuple(v['score'][7*rate+src['columns'].index(
                k if k=='B' else k+str(v['slot']))] for k in 'BOMC')
        actual=[row(r) for r in src['examples']]
        self.assertEqual(len(actual),1488)
        self.assertEqual(gains(actual),[46,67,47,23])
        self.assertEqual(len(witness),2)
        p=signed_gain.run()
        for rec,counts,bound in zip(witness,([53,77,22,31],[53,33,57,40]),('floor','ceiling'),strict=True):
            self.assertEqual(len(rec['table']),186)
            alt=[]
            for i,cells in enumerate(rec['table']):
                self.assertEqual(len(cells),16)
                self.assertTrue(all(type(x) is int and x>=0 for x in cells))
                self.assertEqual(sum(cells),8)
                slots=actual[8*i:8*i+8]
                pairs={k:[] for k in product((0,1),repeat=2)}
                for n,(b,o,m,c) in zip(cells,product((0,1),repeat=4),strict=True):
                    pairs[b,o].extend([(m,c)]*n)
                proposal=[(b,o,*pairs[b,o].pop()) for b,o,_,_ in slots]
                self.assertTrue(all(not v for v in pairs.values()))
                self.assertEqual(projections(proposal,1),projections(slots,1))
                alt.extend(proposal)
            self.assertEqual(projections(alt,2),projections(actual,2))
            self.assertEqual(gains(alt),counts)
            self.assertEqual(counts[2]-counts[1],p[bound])


if __name__=='__main__':unittest.main()
