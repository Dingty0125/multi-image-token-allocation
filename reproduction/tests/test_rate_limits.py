"""Arithmetic checks for rate limits, orientation labels and the held-out comparisons."""
import unittest
from itertools import product
from analysis import rate_limits as limits
from analysis.rates import DATA,RATES
from rerun.jobs import plan

class Limits(unittest.TestCase):
    def test_nominal_sides_and_counts(self):
        for i,t in enumerate(RATES):
            ids=[limits.lookup(t,'B',1)]+[limits.lookup(t,arm,j) for arm in 'MCO' for j in (0,1)]
            self.assertEqual(ids,list(range(i*7,i*7+7)))
            self.assertEqual(limits.lookup(t,'B',0),ids[0])

    def test_all_extreme_assignments(self):
        for flag in ('cap','tie'):
            for d in (0,1):
                j=[limits.lookup(t,a,d) for t in ('n4','f1') for a in 'MC']
                for bits in product((0,1),repeat=4):
                    row={'score':[.5]*49,'cap':[0]*49,'tie':[0]*49}
                    for k,val in zip(j,bits):row[flag][k]=val
                    flags=('cap','tie')
                    v=limits.combine(row,'score',d,flags)['n4-f1.M-C']
                    support=[]
                    for values in product(*[(0.,1.) if bit else (.5,) for bit in bits]):
                        a,b,c,e=values
                        support.append(a-b-c+e)
                    self.assertEqual(v,(min(support),0.,max(support)))

    def test_group_weight(self):
        a={'slot':1,'group':0,'score':[0]*49,'cap':[0]*49}
        a['score'][2]=1
        b=dict(a,group=1,slot=0)
        r=limits.report(dict(groups=2,examples=[a,a,a,b]))
        self.assertEqual(r['n1.M-C'],dict(lo=.5,est=.5,hi=.5))

    def test_prerequisites(self):
        self.assertEqual([u.key for u in plan(['rktrain7'])],['pceval3','rktrain3','rktrain7'])
        self.assertEqual([u.key for u in plan(['rksm7'])],['pcdev3','rksm3','rksm7'])

    def test_replication_estimands(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy is optional for the basic replay')
        from analysis.receipt_rates import family,contrasts
        for d in (0,1):
            rows=[]
            for g in range(32):
                x=[0]*49
                if g<30:
                    for i in (29+2+d,22+d,1+2+d):x[i]=1
                rows.extend([dict(slot=d,group=g,score=x,changes=[1]*21)]*8)
            src=dict(groups=32,examples=rows)
            m=contrasts(src)
            self.assertTrue(np.array_equal(m[:30],np.tile([-1,1,2,-1,2],(30,1))))
            self.assertFalse(m[30:].any())
            s=family(src)
            self.assertEqual(s['seed'],261217)
            self.assertTrue(all(x['interval'] and x['also_flip'] for x in s['reversal'].values()))
            self.assertEqual(s['scores']['n4-f1.M-C']['net_count'],480)

if __name__=='__main__':unittest.main()
