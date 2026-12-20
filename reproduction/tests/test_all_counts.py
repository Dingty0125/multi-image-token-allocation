import unittest
from analysis import all_counts as a


class CountTests(unittest.TestCase):
    def test_loci(self):
        r=a.affected([0,0])
        self.assertEqual(len(r),770)
        self.assertEqual(set(i for i,j in r),{36,144})
        self.assertTrue(all(len(v)==1 for v in r.values()))
        b=a.affected([1,0])
        self.assertEqual(len(b),769)
        self.assertEqual([pair for pair,v in b.items() if len(v)==2],[(36,144)])
        self.assertEqual(b[36,144],[0,1])
        for d in (r,b):
            self.assertEqual(sum(sum(x)==288 for x in d),2)

    def test_queries(self):
        labels=[1,0,0,-1]
        z={(3,2):[0]*4,(1,4):[2,2,2,2]}
        self.assertEqual(a.queries(z,[0]*4)['minimum'],0)
        self.assertIsNone(a.queries(z,labels)['minimum'])
        z[144,144]=[0,0,1,1]
        self.assertIsNone(a.queries(z,labels)['minimum'])
        z[36,252]=[0,1,0,1]
        self.assertEqual(a.queries(z,labels)['minimum'],2)
        z[36,144]=[1,2,2,3]
        self.assertEqual(a.queries(z,labels)['minimum'],1)
        self.assertEqual(a.queries(z,list(a.POLS))['minimum'],2)
        z[36,144]=[1,3,2,4]
        self.assertEqual(a.queries(z,list(a.POLS))['minimum'],1)

    def test_abstract_three_questions(self):
        readings={(1,1):[0,0,0,1],(1,2):[0,0,1,0],(2,2):[0,1,0,0]}
        self.assertEqual(a.queries(readings,list(a.POLS))['minimum'],3)

    def test_allocation_omission(self):
        sides=[1,0]
        raw=[]
        for pair,obs in sorted(a.affected(sides).items()):
            xs=[[0,0,0,0,.25,.25,2] for k in range(2**len(obs))]
            z=dict(counts=list(pair),paired=xs)
            if sum(pair) in a.WIDTHS or len(obs)==2:
                z['extra']=dict(single=xs,native=xs,plain=xs)
            raw.append(z)
        r=a.probe(raw,sides,[1,0,0,-1])
        self.assertEqual(r['main_generations'],1540)
        self.assertEqual(r['analysis']['all']['total'],148224)
        self.assertEqual(r['analysis']['rates']['total'],964)
        self.assertEqual(r['analysis']['rates']['affected'],7)
        self.assertIsNone(r['analysis']['all']['answer']['minimum'])
        with self.assertRaises(AssertionError):
            a.probe(raw[:-1],sides,[1,0,0,-1])


if __name__=='__main__':
    unittest.main()
