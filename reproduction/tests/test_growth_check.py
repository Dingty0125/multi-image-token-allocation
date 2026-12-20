import unittest
from collections import Counter
try:
    from rerun.growth_check import examine
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    examine=None


@unittest.skipIf(examine is None,'Requires numpy')
class CheckDevelopment(unittest.TestCase):
    def example(self):
        values=[dict(pred=str(x),generated=1,gaps=[1],tokens=[x]) for x in range(1,8)]
        controls={'single':values,'reverse':{'answers':values[::-1]},'mirror':{'answers':values},
                  'direct':values[::3],'top':[True,True,True],'cos':[.99,.999,1.]}
        for k in ('single','reverse','mirror'):
            controls[k+'_max_abs']=[.05]*7
        return {'anchors':controls,'outputs':values}

    def test_threshold(self):
        t=Counter()
        examine(t,self.example(),'4',True)
        self.assertEqual(t['direct_checked'],3)
        self.assertEqual(t['direct_cos_review'],1)
        self.assertEqual(t['direct_score'],0)
        self.assertEqual(t['reverse_score'],0)
        self.assertEqual(t['mirror_max_abs'],.05)
        self.assertEqual(t['single_checked'],7)

    def test_drift(self):
        t=Counter()
        r=self.example()
        r['anchors']['direct'][1]=dict(pred='5',generated=2)
        examine(t,r,'4',True)
        for k in ('pred','length','score','exact'):
            self.assertEqual(t['direct_'+k],1)
        with self.assertRaises(ValueError):
            examine(t,r,'4',False)
        r['anchors']['cos'][0]=float('nan')
        with self.assertRaises(ValueError):
            examine(t,r,'4',True)


if __name__=='__main__':
    unittest.main()
