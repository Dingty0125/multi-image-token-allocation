import unittest
from analysis import ordinary as o, period as p, grids
from rerun import period as mark


class TestControls(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(o.charge('mheval3')['equal'],384)
        self.assertEqual(o.charge('mppevals')['total'],810)
        self.assertTrue(o.charge('mppeval7')['external'])
        self.assertFalse(o.charge('mppeval3')['external'])
        for key in sum(o.PANELS,()):
            c=o.charge(key)
            self.assertEqual(c['equal'],c['reader']+c['preview'])

    def test_corners(self):
        for key in sum(o.PANELS,()):
            data=o.load(key)
            detail,fx=o.statistics(data,0)
            for t in o.ANCHORS:
                self.assertLessEqual(detail['by_anchor'][t]['grades'],detail['by_anchor'][t]['strings'])
            self.assertEqual(len(fx['gain_drift']),data['groups'])
            if not key.startswith('mpp'):
                self.assertEqual(detail['means']['hard'],detail['means']['quota8'])

    def test_swapped_raw_grades(self):
        key='mppeval7'
        data=o.load(key)
        data['examples'][0]['scores']['plainO'][0]=.11111111
        with self.assertRaises(AssertionError):
            o.check(data,grids.load(grids.DATA/(key+'.json.gz')))


class TestFullStop(unittest.TestCase):
    def test_one(self):
        cases=[('A.','a',0,1),('A..','A',0,0),(' A .  ','A',0,1),
               ('A.,','A',0,0),('3.140.','3.14',0,0),('3.14.','3.14',0,1),
               ('a','a.',0,1),('Dr. B.','Dr B',0,0),('None','None',0,0),
               ('', '',0,0),('U.S.','u.s.',1,1),('3.','3.0',0,0)]
        for pred,ref,a,b in cases:
            rec=mark.record({'pred':pred,'capped':False},[ref])
            self.assertEqual(rec[1:3],[a,b])

    def test_counter(self):
        cells=[mark.record({'pred':v,'capped':0},['one']) for v in ('one','one.','two.')]
        self.assertEqual(p.counts(cells),dict(before=1,after=2,gained=1,lost=0,capped=0,terminal=2))

    def test_data(self):
        for key in p.DOC:
            data=p.load(key)
            detail,effects=p.summaries(data)
            self.assertEqual(len(detail['summary']),16)
            self.assertEqual(len(effects),21)
            self.assertEqual(len(effects['M-C.exact']),173)
            for k,v in detail['summary'].items():
                self.assertEqual(v['records']['lost'],0)
            self.assertEqual(detail['references']['terminal'],68)

if __name__=='__main__':
    unittest.main()
