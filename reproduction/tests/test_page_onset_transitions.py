"""Independent identities for original-question onset. Uses synthetic and historical controls."""
import itertools
import unittest
import numpy as np

from analysis import page_onset as po


def direct(grades):
    b,o,mp,cp,mq,cq=grades
    cuts=sorted(set(grades))
    cells=np.zeros((4,4))
    for a,t in zip(cuts,cuts[1:]):
        if b<t<=o:
            i=int(cp>=t)+2*int(mp>=t)
            j=int(cq>=t)+2*int(mq>=t)
            cells[i,j]+=t-a
    def s(a,b):
        return sum((i==2)-(i==1) for i in [a,b])
    x=np.zeros(6)
    for i,j in itertools.product(range(4),repeat=2):
        x+=cells[i,j]*np.array([s(i,0),s(0,j),s(j,0)-s(i,0),i!=j,(i,j)==(1,2),(i,j)==(2,1)])
    return cells,x


class PageTransitions(unittest.TestCase):
    def test_fractional_endpoints(self):
        choices=[0,.5,.75,1]
        grid=np.array(list(itertools.product(choices,repeat=6)))
        observed,ys=po.contributions(grid)
        oracle=[direct(r) for r in grid]
        np.testing.assert_array_equal(observed,[p[0] for p in oracle])
        np.testing.assert_array_equal(ys,[p[1] for p in oracle])
        for i in [0,1,197,2339,4088,4095]:
            d=po.details(observed[i])
            self.assertEqual(d['delta'],d['direct']+d['both_net']+d['neither_net'])

    def test_fractional_residual_after_aggregation(self):
        z=np.zeros((834,6))
        z[:500]=[0,1,1,0,1,0]
        z[500]=[0,.8,0,1,1,0]
        x=po.summary(z,np.arange(834)%173)
        self.assertAlmostEqual(x["raw"]["delta"],1.6)
        self.assertAlmostEqual(x["raw"]["movement"],.8)
        self.assertAlmostEqual(x["raw"]["residual"],0.)
        self.assertAlmostEqual(x["raw"]["direct"],1.6)

    def test_alignment(self):
        a=np.array([range(9) for _ in range(2)])
        x=np.column_stack((a,9+a))
        for k in (0,4,8):x[:,k+9]=x[:,k]
        v,w=po.orient(x,[0,1])
        self.assertEqual(v.tolist(),[[4,8,5,7,14,16],[4,0,3,1,12,10]])
        self.assertEqual(w.tolist(),[0,8])
        x[1,9]+=1
        with self.assertRaises(AssertionError):po.orient(x,[0,1])

    def test_flags_change_membership(self):
        # One shared O controls eligibility, so the two level extrema cannot be subtracted.
        cell=np.array([0,0,1,0,1,0])
        mask=[False,True,False,False,False,False]
        m=po.envelope(cell,mask,True)
        np.testing.assert_array_equal(m[:3],[[0,1],[0,1],[0,0]])
        m=po.envelope(np.zeros(6),[True]*6,True)
        np.testing.assert_array_equal(m,[[-1,1],[-1,1],[-2,2],[0,1],[0,1],[0,1]])

    def test_fixed_knots(self):
        rng=np.random.default_rng(7240)
        for _ in range(36):
            bits=rng.integers(2,size=6)
            y=rng.integers(3,size=6)/2
            pool=list(itertools.product(*[(0,.25,.5,.75,1) if f else [a] for f,a in zip(bits,y)]))
            fixed=po.envelope(y,bits,False)
            alt=po.stats(po.transitions(pool))
            np.testing.assert_array_equal(fixed,np.stack((alt.min(axis=0),alt.max(axis=0)),axis=1))

    def test_repeated_references(self):
        # Distinct rows with an identical input can cancel after averaging the grades.
        v=np.array([[0,1,1,0,0,1],[1,0,0,1,1,0],[0,1,1,0,1,0]],float)
        g=np.array([0,0,1])
        self.assertEqual(po.summary(v,g,2)["points"]["gain"],75.)
        x=po.distinct(v,g,np.array([4,4,8]))
        self.assertEqual(x["merged"]["points"]["gain"],50.)
        self.assertEqual(x["unique"]["points"]["gain"],100.)
        self.assertEqual(x["unique"]["components"],1)
        self.assertEqual(x["merged"]["components"],2)
        counts=po.flag_counts(np.array([[1,1],[1,1],[1,0]]),g,np.array([4,4,8]))
        self.assertEqual(counts,dict(inputs=2,marked=5,records=3,components=2,calls=3,denominator=4))

    def test_other_thresholds(self):
        z=np.array([[0,1,0,1,1,0],[.5,.75,1,0,0,1],[.75,0,1,0,1,0]])
        g=np.array([0,0,1])
        u=po.outside(z,g)
        a=po.summary(z,g,2)["points"]
        for k,v in u["full"].items():
            self.assertAlmostEqual(u["other"][k]+a[k],v)
        self.assertAlmostEqual(a["forward"],25.)
        self.assertAlmostEqual(a["reverse"],6.25)
        self.assertAlmostEqual(a["delta"],37.5)

    def test_bootstrap(self):
        z=np.array([[1.,1.,2.,0.],[0.,0.,1.,0.],[-1.,0.,1.,0.],[1.,0.,0.,0.]])
        n=1031
        vals,m=po.simultaneous(z,n,980,261400)
        ix=np.random.Generator(np.random.PCG64(261400)).integers(4,size=(n,4))
        v=z[ix,:3].mean(axis=1)
        se=v.std(axis=0,ddof=1)
        threshold=sorted((np.abs(v-z[:,:3].mean(axis=0))/se).max(axis=1))[979]
        self.assertAlmostEqual(threshold,m["critical"])
        for j in range(3):
            self.assertAlmostEqual(vals[j]["se"],se[j])
            self.assertAlmostEqual(vals[j]["high"],z[:,j].mean()+se[j]*threshold)
        self.assertIsNone(vals[3]["high"])
        self.assertEqual(m["calibrated"],3)
        self.assertIsNone(po.simultaneous(np.ones((4,3)),100,95)[1]["critical"])

    def test_reversal_decision(self):
        y=dict(low=0.1,high=1.)
        n=dict(low=-1.,high=-.1)
        w=dict(low=-.3,high=.1)
        self.assertTrue(po.decision(dict(P=n,Q=y,delta=y))["reversal"])
        self.assertFalse(po.decision(dict(P=w,Q=y,delta=y))["reversal"])
        self.assertFalse(po.decision(dict(P=y,Q=y,delta=y))["reversal"])

    def test_original_join(self):
        slots=po.preview.replay()
        for name in ("mppevals","mppeval7"):
            pack=po.preview.load(po.DATA/"grids"/(name+".json.gz"))["examples"]
            group=np.array([r["group"] for r in pack])
            physical=np.array([r["input_group"] for r in pack])
            self.assertEqual(len(set(physical)),831)
            self.assertEqual(slots,[r["slot"] for r in pack])
            self.assertEqual((group[1:]<group[:-1]).sum(),0)
            for k in ("score","exact"):
                old=np.asarray([r[k][:9] for r in pack])
                v,_=po.orient(np.column_stack((old,old)),slots)
                m=po.summary(v,group)
                self.assertEqual(m["points"]["movement"],0)
                self.assertEqual(m["points"]["delta"],0)
                self.assertEqual(po.distinct(v,group,physical)["unique"]["records"],828)
                h=np.array([direct(r)[1][1] for r in v])
                exact=np.mean([h[group==j].mean() for j in range(173)])*100
                self.assertAlmostEqual(m["points"]["Q"],exact)
                self.assertAlmostEqual(po.by_group(group,h).mean()*100,exact)


if __name__=="__main__":
    unittest.main()
