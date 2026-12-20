import unittest
from analysis.endpoint_replay import assess, RATES
from analysis.persistent_gains import flags


def build():
    levels={}
    for h in RATES:
        def cell(v):
            return dict(now=[v,v,v,0,.5,.25,2],old=v,archived=True)
        m=int(h in ('n3','n4','f3'))
        row=dict(B=cell(0),O=cell(1),M=cell(m),C=cell(1-m))
        if h.startswith('n'):
            for s in 'BO':row[s]['direct']=row[s]['now'][:]
        levels[h]=row
    return levels


class EndpointTests(unittest.TestCase):
    def test_perfect(self):
        self.assertTrue(all(assess(build()).values()))

    def test_stop_tie(self):
        z=build()
        z['n2']['M']['now'][5]=0
        x=assess(z)
        self.assertTrue(x['persistent'] and x['endpoint_robust'])
        self.assertFalse(x['persistent_robust'])

    def test_string(self):
        z=build()
        z['f2']['O']['now'][0]=3
        x=assess(z)
        self.assertTrue(x['strict_native'] and x['all_robust'])
        self.assertFalse(x['same_all'])

    def test_drift(self):
        z=build()
        z['n1']['B']['direct'][0]=2
        x=assess(z)
        self.assertTrue(x['same_direction'])
        self.assertFalse(x['strict_native'] or x['strict_all'])

    def test_different_compression(self):
        z=build()
        z['f1']['M']['now'][1]=1
        x=assess(z)
        self.assertTrue(x['strict_native'])
        self.assertFalse(x['both_scales'] or x['strict_all'])

    def test_transition(self):
        z={'n1.M-C':1,'f1.M-C':0,'n4.M-C':-1}
        self.assertTrue(flags(z)['toward_c'])
        self.assertFalse(flags(z,'f1')['reversal'])


if __name__=='__main__':
    unittest.main()
