import unittest
from itertools import product
import numpy as np
from analysis import neutral_page as study


class NeutralComparison(unittest.TestCase):
    def test_mirrored(self):
        table=np.tile(np.arange(18),(2,1))
        table[:,13]=4
        np.testing.assert_array_equal(study.orient(table,[0,1],7),[[4,5,7,6,8],[4,3,1,2,0]])
        np.testing.assert_array_equal(study.orient(table,[0,1],3),[[4,14,16,15,17],[4,12,10,11,9]])
        for bad in ([0,2],[-1,0]):
            with self.assertRaises(AssertionError):study.orient(table,bad,7)
        table[1,13]+=1
        with self.assertRaises(AssertionError):study.orient(table,[1,0],3)

    def test_eligibility(self):
        table=np.array([[0.,1.,0.,1.,1.],[.5,1.,.5,.6,.8],[1.,0.,1.,1.,0.]])
        target=[[0.,1.,0.,1.,1.],[0.,.3,0.,.1,.3],[0.,0.,0.,0.,0.]]
        np.testing.assert_allclose(study.credits(table),target,atol=1e-14)
        v=study.levels(table,np.array([0,1,1]))
        self.assertAlmostEqual(v["kept"]["O"],57.5)
        self.assertAlmostEqual(v["kept"]["R"],52.5)
        self.assertEqual(v["positive"],dict(records=2,components=2))
        self.assertAlmostEqual(v["effects"]["KMR"],5.)
        self.assertAlmostEqual(v["effects"]["RO"],20.)

    def test_exact(self):
        for z in product(range(2),repeat=5):
            b,m,c,r,o=z
            d=[r-o,m-c,m-r,r-c]
            h=[v*(1-b)*o for v in d[-3:]]
            np.testing.assert_array_equal(study.contrasts([z]),[d+h])
        lo=study.envelope([1,0,1,1,0],[1,1,1,1,1],True)
        np.testing.assert_array_equal(lo,[[-1.,1.]]*7)

    def test_free_anchor(self):
        row=[.75,.5,1.,.75,.5]
        for free in product(range(2),repeat=5):
            direct=[]
            for b,m,c,r,o in product(*[np.arange(5)/4 if f else [v] for v,f in zip(row,free)]):
                d=[r-o,m-c,m-r,r-c]
                vals=[sum(.25 for t in (.25,.5,.75,1.) if b<t<=o and v>=t) for v in (m,c,r)]
                a,u,v=vals
                direct.append(d+[a-u,a-v,v-u])
            direct=np.array(direct)
            np.testing.assert_array_equal(study.envelope(row,free,False),
                np.stack([direct.min(axis=0),direct.max(axis=0)],axis=1))

    def test_cancelled(self):
        self.assertEqual(study.sign(0.,1.),0)
        self.assertEqual(study.sign(-1.,0.),0)
        self.assertEqual(study.sign(-1.,-.01),-1)

    def test_zero_endpoint_and_constant(self):
        # Three active components produce a negative estimate with upper endpoint zero.
        data=np.zeros((173,28))
        data[:3,0]=-100*9/16
        data[:,1]=100*(.6-.5)
        data[:20,1]=100*(.8-.7)
        out,b=study.simultaneous(data)
        self.assertEqual(b["calibrated"],1)
        self.assertEqual(out[0]["high"],0.)
        self.assertEqual(study.sign(out[0]["low"],out[0]["high"]),0)
        self.assertIsNone(out[1]["low"])
        self.assertEqual(out[1]["value"],10.)
        r,_=study.simultaneous(-data)
        self.assertEqual(r[0]["low"],0.)
        self.assertEqual(study.sign(r[0]["low"],r[0]["high"]),0)
        u,b=study.simultaneous(data[:,1:])
        self.assertEqual(b["calibrated"],0)
        self.assertIsNone(b["critical"])
        self.assertTrue(all(v["se"] is None for v in u))

    def test_full_component_credits(self):
        z=np.array([[0.,.6,.6,.6,.5],[0.,.8,.8,.8,.7]]*3)
        z0=study.groups(z,np.array([0,0,0,1,1,2]))
        r,b=study.simultaneous(z0,draws=64,order=61)
        self.assertEqual(b["calibrated"],0)
        self.assertEqual(r[0]["value"],10.)
        self.assertTrue(all(v["low"] is None for v in r))

    def test_large_integers(self):
        from analysis.neutral_precision import integer_dot
        rows=np.array([[3,0,0],[1,1,1],[0,1,2]],dtype=np.int16)
        a,b,c=13**70,-(17**51),9
        self.assertEqual(integer_dot(rows,[a,b,c]),[3*a,a+b+c,b+2*c])

    def test_grade_bound(self):
        from analysis.neutral_precision import exact_outer
        z=np.array([[0.,.6,.5,.7,1.],[0.,.7,.8,.6,1.]])
        group=np.array([0,1])
        u=exact_outer(z,np.zeros_like(z,dtype=bool),group,False)
        self.assertEqual(u[1],[0.,0.])
        self.assertEqual(u[4],[0.,0.])

    def test_pairing(self):
        data=np.array([[1.,0.,1.],[2.,0.,5.],[-4.,0.,2.]])
        draws=87
        order=int(np.ceil((draws-1)*.95))+1
        self.assertEqual(study.ORDER,int(np.ceil((study.DRAWS-1)*.95))+1)
        z,meta=study.simultaneous(data,draws,order,study.SEED)
        self.assertIsNone(z[1]["low"])
        self.assertEqual(meta["calibrated"],2)
        rng=np.random.Generator(np.random.PCG64(study.SEED))
        trials=data[rng.integers(3,size=(draws,3))].mean(axis=1)
        err=trials[:,::2]-data.mean(axis=0)[::2]
        largest=np.max(abs(err)/err.std(axis=0,ddof=1),axis=1)
        self.assertAlmostEqual(meta["critical"],float(np.quantile(largest,.95,method="higher")))

    def test_underflow(self):
        from fractions import Fraction as F
        # A strictly positive rational endpoint may round to zero for display.
        tiny=F(1,10**330)
        est=[dict(value=1.,low=.5,high=2.,bootstrap_direction=1) for _ in study.TERMS]
        data=dict(effects={t:1 for t in study.TERMS},
                  outer={t:[tiny,2] for t in study.TERMS})
        study.decide(data,est)
        self.assertEqual(float(tiny),0.)
        self.assertTrue(all(v["direction"]==1 for v in est))
        self.assertTrue(all(F(v["bounds_exact"][0])==tiny for v in est))
        from analysis.neutral_precision import simultaneous
        _,meta=simultaneous([[tiny],[tiny],[tiny]],draws=16,order=16)
        self.assertEqual(meta["calibrated"],0)
        z,_=simultaneous([[tiny],[tiny*2],[tiny*3]],draws=50,order=50)
        self.assertIn("underflow",z[0])
        self.assertEqual(z[0]["bootstrap_direction"],1)
        for s in (1,-1):
            for edge in (tiny,F()):
                pair=sorted([s*edge,s*2])
                info=dict(effects={t:s for t in study.TERMS},outer={t:pair for t in study.TERMS})
                e=[dict(value=s,low=s-.1,high=s+.1,bootstrap_direction=s) for _ in study.TERMS]
                study.decide(info,e)
                self.assertTrue(all(v["direction"]==(s if edge else 0) for v in e))
                self.assertEqual([F(v) for v in e[0]["bounds_exact"]],pair)
            z,_=simultaneous([[s*tiny],[s*tiny*2],[s*tiny*3]],draws=50,order=50)
            self.assertEqual(z[0]["bootstrap_direction"],s)

    def test_display_only_edges(self):
        from fractions import Fraction as F
        from analysis.neutral_precision import rational_text,simultaneous
        tiny=F(1,10**330)
        z,_=simultaneous([[-tiny],[tiny],[0]],draws=53,order=51)
        self.assertEqual(z[0]["bootstrap_direction"],0)
        self.assertIn("underflow",z[0])
        x=F(-(10**8100+1),10**8060+7)
        left,right=rational_text(x).split("/")
        self.assertEqual(F(int(left,0),int(right,0)),x)

    def test_signs(self):
        r=dict(effects={t:0. for t in study.TERMS},outer={t:[-1.,1.] for t in study.TERMS})
        est=[dict(value=0.,low=None,high=None,bootstrap_direction=None) for _ in study.TERMS]
        for i in (1,2,4,5):
            t=study.TERMS[i]
            s=1 if i in (1,4) else -1
            r["effects"][t]=s
            est[i].update(value=s,low=s-.1,high=s+.1,bootstrap_direction=s)
            r["outer"][t]=sorted([s,0. if i==5 else s*2])
        study.decide(r,est)
        self.assertEqual(r["reversal"],{"all":True,"kept":False})
        self.assertIsNone(r["intervals"]["RO"]["direction"])
        self.assertEqual(r["intervals"]["KMR"]["direction"],0)
