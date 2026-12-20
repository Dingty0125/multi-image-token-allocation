from copy import deepcopy
import unittest
try:
    import numpy as np
    from analysis import share_swap as a
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    np=None


@unittest.skipIf(np is None,'Requires NumPy')
class SwapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src=a.read(a.DATA/'tceval3.json.gz')

    def test_mirror(self):
        self.assertEqual(a.orient(list(range(9)),1),list(range(8,-1,-1)))
        row=dict(group=0,display=1,iteration=3,annotated=1,slot=1)
        z={**row,'score':[[9*j+k for k in range(9)] for j in range(4)]}
        ordinary={**row,'score':list(range(100,109))}
        v=a.cells(z,ordinary,'score')
        self.assertEqual([v[k] for k in ('R','T','J','H','M')],[3,12,21,30,103])
        self.assertEqual([v[k] for k in ('Jprime','Jminus','Jplus')],[19,24,20])
        self.assertEqual(v['interaction'],21-12-3+4)
        self.assertEqual(v['change_vs_control'],30-103-(4-104))
        with self.assertRaises(AssertionError):
            a.cells(z,{**ordinary,'slot':0},'score')

    def test_reject_pooled_endpoints(self):
        bad=deepcopy(self.src)
        bad['examples'][0]['score'][2][8]^=1
        with self.assertRaises(AssertionError):a.validate(bad)

    def test_reject_changing_fixed_total(self):
        bad=deepcopy(self.src)
        bad['examples'][2]['dose'][0][0][2]=.01
        with self.assertRaises(AssertionError):a.validate(bad)

    def test_reject_mixed_donor(self):
        bad=deepcopy(self.src)
        bad['examples'][1]['dose'][1][1][5]+=.002
        with self.assertRaises(AssertionError):a.validate(bad)

    def test_corrupt_pairing(self):
        bad=deepcopy(self.src)
        bad['examples'][0],bad['examples'][1]=bad['examples'][1],bad['examples'][0]
        with self.assertRaises(AssertionError):a.validate(bad)
        bad=deepcopy(self.src)
        bad['run_order'][1]=bad['run_order'][2]
        with self.assertRaises(AssertionError):a.validate(bad)

    def test_two_group_probabilities(self):
        # A genuine transplant must change only one selected group share in the separate arms.
        for key in a.PANELS:
            s=a.read(a.DATA/(key+'.json.gz'))
            for row in s['examples']:
                rel,total,joint,_=np.array(row['dose'])
                np.testing.assert_allclose(rel[:,5],joint[:,5],atol=1.e-6)
                np.testing.assert_allclose(total[:,4],joint[:,4],atol=1.e-6)
                # The total-variation norm of the three-group mean is bounded by mean TV.
                for d in (rel,total,joint):
                    tv,da,dv=d[:,0],d[:,1],d[:,2]
                    self.assertTrue((tv+2e-6>=(abs(da)+abs(dv-da)+abs(dv))/2).all())

    def test_cells_match_group_contrasts(self):
        for key,errors in zip(('theval3','tceval3'),(86,8),strict=True):
            o=a.run(key,'score')
            self.assertEqual(o['wrong'],errors)
            self.assertEqual(len(o['primary']['scores']),12)
            self.assertEqual(len(o['matched']['scores']),8)
            self.assertEqual(o['requests'],8*o['groups'])
            p=o['points']
            self.assertAlmostEqual(p['J-B']-p['R-B']-p['T-B'],p['interaction'])
            for k in ('primary','matched'):
                for name,row in o[k]['scores'].items():
                    self.assertAlmostEqual(row['est'],p[name])
                    if 'sim_lo' in row:
                        self.assertLessEqual(row['sim_lo'],row['est'])
                        self.assertLessEqual(row['est'],row['sim_hi'])
