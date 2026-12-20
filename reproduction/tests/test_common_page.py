import itertools
from fractions import Fraction
import unittest
import numpy as np
from analysis import common_page as trial


class CommonPageTest(unittest.TestCase):
    def test_optimal_different_slots(self):
        x = np.eye(3)
        y = trial.scores(x,np.arange(3))
        np.testing.assert_allclose(y,[1,1/3,1,1/3,1/3,1/3,2/3,2/3,0])

    def test_common_chosen_page_outside_oracle(self):
        x = np.array([[.1,.6,1.],[.8,.1,1.]])
        y = trial.scores(x,np.array([1,0]))
        np.testing.assert_allclose(y[[0,1,2,6,7,8]],[.7,1.,1.,-.3,0,.3])

    def test_no_double_count_on_same_slot(self):
        x = np.array([[.9,.1],[.8,.7]])
        h = np.array([0,0])
        free = np.ones_like(x,bool)
        np.testing.assert_allclose(trial.bounds(x,h,free),[-1,0])

    def test_single_row_and_single_column(self):
        q = trial.scores(np.array([[.2,.7]]),np.array([0]))
        self.assertAlmostEqual(q[6],-.5)
        self.assertEqual(q[7],0.)
        np.testing.assert_allclose(trial.bounds(np.ones((3,1)),np.zeros(3,int),
                                               np.ones((3,1),bool)),[0,0])

    def test_oracle_changes_after_filter(self):
        x = np.repeat(np.array([[0.,1.],[1.,.4],[1.,.1]])[:,:,None],4,axis=2)
        h = np.array([1,0,0])
        f = np.zeros((2,3,2),bool)
        a = trial.display(x,h,f,np.array([1,1,1],bool),Fraction(1,3))
        b = trial.display(x,h,f,np.array([1,0,0],bool),Fraction(1,3))
        self.assertAlmostEqual(a["values"][0,1],2/3)
        self.assertAlmostEqual(b["values"][0,1],1)
        self.assertAlmostEqual(b["values"][0,5],1/3)
        self.assertEqual(b["weight"],Fraction(1,3))
        self.assertIsNone(trial.display(x,h,f,np.zeros(3,bool),Fraction(1,3)))

    def test_sharp_under_shared_calls(self):
        # Independently enumerate every endpoint assignment, including the selected slot.
        rng = np.random.default_rng(1429)
        for n,m in ((2,2),(2,3),(3,2)):
            x = rng.integers(0,6,size=(n,m))/5
            for h in itertools.product(range(m),repeat=n):
                for mask in itertools.product((False,True),repeat=n*m):
                    free = np.reshape(mask,x.shape)
                    all_delta=[]
                    for vals in itertools.product((0.,1.),repeat=sum(mask)):
                        z=x.copy()
                        z[free]=vals
                        delta=min(sum(z[i,p]-z[i,j] for i,p in enumerate(h))/n for j in range(m))
                        all_delta.append(delta)
                    lo,hi=trial.bounds(x,np.array(h),free)
                    self.assertAlmostEqual(min(all_delta),lo)
                    self.assertAlmostEqual(max(all_delta),hi)

    def test_weights_are_not_display_counts(self):
        def row(x,h,w):
            y = np.repeat(np.asarray(x,float)[:,:,None],4,axis=2)
            n,m,_=y.shape
            return trial.display(y,np.array(h),np.zeros((2,n,m),bool),np.ones(n,bool),w)
        a=row([[1,0],[0,1]],[0,1],Fraction(1,8))
        b=row([[0,1],[0,1]],[0,0],Fraction(1,4))
        z=trial.overview([a,b])
        self.assertAlmostEqual(z["scores"]["ANLS"]["C-U"],-.5)
        self.assertEqual(z["multiple_picks"],1)
        self.assertEqual(z["scores"]["exact"]["displays"],dict(positive=1,negative=1,tied=0))

    def test_reject_invalid_input(self):
        for x,h in [([[1.]],[-1]),([[.8]],[1]),([[np.nan]],[0]),([[1.01]],[0]),([[.5]],[0.])]:
            with self.assertRaises(AssertionError):
                trial.scores(np.array(x),np.array(h))

    def test_two_signed_limits_four_member_family(self):
        center = np.array([.20,.12,.02,.03])
        rng = np.random.default_rng(897)
        reps = np.clip(center + rng.normal(size=(10000,4))*[.01,.01,.035,.005],0,1)
        result = trial.calibrated(center,reps)
        self.assertTrue(result["separated"])
        self.assertFalse(result["all_positive"])
        self.assertEqual(list(result["interval"]),list(trial.FAMILY))
        self.assertLess(result["interval"]["MP.V-U"]["low"],0.)
        sd = reps.std(axis=0,ddof=1)
        ref = sorted(np.abs((reps-center)/sd).max(axis=1))[9499]
        self.assertAlmostEqual(result["critical"],ref)
        reps[:,2] = .02
        self.assertFalse(trial.calibrated(center,reps)["valid"])
        self.assertFalse(trial.calibrated(center,reps)["separated"])
