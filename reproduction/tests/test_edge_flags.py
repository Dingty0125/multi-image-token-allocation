"""A tie on an unrelated arm is different from a tie on every failed comparison."""
import copy
import unittest
from analysis import edge_flags as f


def make():
    def cells(values):
        return [[k,float(k),k,0,.125] for k in values]
    x=dict(B=cells([0,0,1]),M=cells([0,1,0]),O=cells([1,1,1]),C=cells([0,0,0]))
    # Only T0, TT and TR are distinct signs with the same ordinary output as 00.
    z={m:copy.deepcopy(x) for m in ('batch','single','again','reverse')}
    z['plain']=copy.deepcopy({k:x[k] for k in 'BO'})
    return z


class Locations(unittest.TestCase):
    def test_confirmed(self):
        self.assertIsNone(f.failure(make(),1))

    def test_accidental_flag(self):
        z=make()
        z['reverse']['M'][2][-1]=0.
        z['single']['M'][1][0]=2
        z['single']['C'][1][3]=1
        problems,n=f.failure(z,1)
        self.assertEqual(n,3)
        self.assertEqual(problems['request'],{'tie','cap','drift_single'})
        self.assertEqual(problems['some'],{'cap','drift_single'})
        self.assertEqual(problems['every'],{'drift_single'})

    def test_surviving_pair(self):
        z=make()
        z['single']['C'][1][3]=1
        self.assertIsNone(f.failure(z,1))

    def test_shared_flag(self):
        z=make()
        z['plain']['O'][0][4]=0.
        z['single']['M'][1]=[0,0.,0,0,.125]
        problems,n=f.failure(z,2)
        self.assertEqual(problems['every'],{'tie','drift_single','grade_drift_single'})


if __name__=='__main__':unittest.main()
