import unittest
from copy import deepcopy
import json
try:
    import numpy as np
    from analysis.execution import DATA
    from analysis.repeats import estimates,report,samples
except ModuleNotFoundError as exc:
    if exc.name!='numpy':
        raise
    np=None
from rerun.payload import verify_record,RECORD


class TestRepetitions(unittest.TestCase):
    @unittest.skipIf(np is None,'numpy')
    def test_deleted_component(self):
        d=dict(records=4,groups=2,signatures=3,duplicates=[dict(rows=[0,1])])
        g=np.array([0,0,1,1])
        v=np.array([[1.],[0.],[0.],[0.]])
        cases={n:estimates(v,g,w) for n,w in samples(d,g)}
        self.assertEqual(cases['exclude']['groups'],1)
        self.assertEqual(cases['exclude']['values'][0],0.)
        self.assertEqual(cases['pick0']['values'][0],.5)
        self.assertEqual(cases['pick1']['values'][0],0.)
        self.assertEqual(cases['distinct']['values'][0],.25)
        with self.assertRaises(AssertionError):
            list(samples(d,[0,1,0,1]))
        d['duplicates'][0]['rows']=[0,0]
        with self.assertRaises(AssertionError):
            list(samples(d,g))

    @unittest.skipIf(np is None,'numpy')
    def test_bundled(self):
        r=report(DATA.parent)
        self.assertEqual([r['summary'][k] for k in ('records','ordered_pairs','groups','signatures')],
                         [834,184,173,831])
        for k in ('score','exact'):
            self.assertEqual(len(r[k]['terms']),27)
            self.assertEqual(len(r[k]['sizes']),11)
            for t in r[k]['terms'].values():
                self.assertLessEqual(t['single_min']-1.e-12,t['distinct'])
                self.assertGreaterEqual(t['single_max']+1.e-12,t['distinct'])

    def test_certificate(self):
        recorded=json.loads(RECORD.read_bytes())
        verified=verify_record(recorded)
        self.assertEqual(verified['layers'],36)
        bad=deepcopy(recorded)
        bad['records']['S576']['bytes']+=2
        with self.assertRaises(ValueError):
            verify_record(bad)
        bad=deepcopy(recorded)
        del bad['records']['dense']
        with self.assertRaises(ValueError):
            verify_record(bad)

