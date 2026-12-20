import unittest
from analysis import matches as a
from rerun.matches import compress


class SignatureTests(unittest.TestCase):
    def test_equivalence(self):
        labels={'label':'yes','answers':['yes']*10}
        def code(v):
            return {'generated':2,'capped':False,'pred':v}
        good,bad,alt=map(code,['yes','no','YES'])
        controls=[good,bad,good]
        def check(anchors):
            return compress('photo',labels,controls+[good,bad],controls+[bad,good],
                            extra=((anchors,anchors),[0,1,2]))
        d=check(controls)
        self.assertEqual(d['direction'],[1,-1])
        self.assertTrue(d['stable'])
        d=check([alt,bad,good])
        self.assertTrue(d['both'])
        self.assertFalse(d['stable'])
        e=compress('photo',labels,controls+[good,bad],[alt,bad,good,bad,good])
        self.assertTrue(e['grade'])
        self.assertFalse(e['strict'])

    def test_all_pairs(self):
        for corpus,n in [('photo',136),('cord',36)]:
            x=a.load(corpus)
            for k,levels in a.report(x).items():
                label=k.split('.')[0]
                parent=n*(8 if label=='timing' else 4)
                if label!='route':
                    self.assertEqual(levels['all']['n'],parent)
                previous=parent
                for tier,d in levels.items():
                    self.assertLessEqual(d['n'],previous)
                    self.assertEqual(d['n'],sum(map(sum,d['matrix'])))
                    self.assertLessEqual(d['opposite'],d['unequal'])
                    self.assertLessEqual(d['opposite_galleries'],d['opposite'])
                    previous=d['n']

if __name__=='__main__':
    unittest.main()
