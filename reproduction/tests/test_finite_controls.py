"""Check selection mixtures and per-request attainable bounds including the shared fallback."""
import unittest
from itertools import product
try:
    import numpy as np
    from analysis import assignment as a, finite_controls as m, strength
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    np=None


def judge(x,d):
    n=(len(x)-3)//2
    pos=(4 if n==8 else 0)+d
    B=x[0]
    nm=max(x[1:n+1])
    nc=max(x[n+1:2*n+1])
    M,C,O=x[1+pos],x[1+n+pos],x[-2+d]
    UM,UC=max(B,nm),max(B,nc)
    return (C-UM,M-UC,UC-UM,O-UM,O-UC),(B,C,M,O,UC,UM,nc,nm)


@unittest.skipIf(np is None,'requires NumPy')
class Finite(unittest.TestCase):
    def test_assignment(self):
        samples=list(product((0,.3,1.),repeat=7))
        for d in (0,1):
            vals=a.measure(samples,[d]*len(samples))
            direct=[]
            for x in samples:
                b=x[0]
                M,C,O=x[1+d::2]
                r,s,t=((z+w)/2 for z,w in zip(x[1::2],x[2::2],strict=True))
                direct.append((M-C,r-s,M-r,C-s,(M-r)-(C-s),O-b,t-b))
            np.testing.assert_allclose(vals,direct,rtol=0,atol=1.e-15)
            for w in (0,.15,.75,1):
                mixed=vals[:,1]+w*vals[:,4]
                np.testing.assert_allclose(mixed,w*vals[:,0]+(1-w)*vals[:,1],atol=1.e-15)

    def test_complete_binary_menus(self):
        # -1 means a grade in [0,1]. Maxima and the common fallback admit corner extrema.
        examples=list(product((-1,0,1),repeat=7))
        q=np.array(examples)
        for d in (0,1):
            observed=np.maximum(q,0)
            res,info=m.bounds(observed,q<0,np.full(len(q),d))
            for i,raw in enumerate(examples):
                setvalues=product(*[([0,1] if j<0 else [j]) for j in raw])
                array=np.asarray([judge(t,d)[0] for t in setvalues])
                self.assertTrue(np.array_equal(res[i,:,0],array.min(axis=0)))
                self.assertTrue(np.array_equal(res[i,:,2],array.max(axis=0)))
                truth,arms=judge(observed[i],d)
                self.assertTrue(np.array_equal(res[i,:,1],truth))
                self.assertTrue(np.array_equal(info[i],arms))

    def test_shared_fallback(self):
        # Changing a flagged B cannot create a difference when all other options are zero.
        tests,info=m.bounds([[.8,0,0,0,0,.6,.4]],[[1,0,0,0,0,0,0]],[0])
        self.assertTrue(np.array_equal(tests[0,2,:],np.zeros(3)))
        self.assertEqual(info[0,4],info[0,5])
        self.assertEqual(info[0,6],0.)
        self.assertEqual(info[0,7],0.)

    def test_larger_controls(self):
        g=np.random.default_rng(87463)
        rows=g.uniform(size=(100,75))
        flags=g.integers(0,2,size=(100,75))
        d=g.integers(0,2,size=100)
        names=strength.columns()
        for level in m.LEVELS:
            sub=None
            for wide in (False,True):
                idx,anchor=m.indexes(names,level,wide)
                x=rows[:,idx]
                f=flags[:,idx]
                stats,info=m.bounds(x,f,d,anchor)
                for j,q in enumerate(x):
                    a,b=judge(q,d[j])
                    self.assertTrue(np.array_equal(stats[j,:,1],a))
                    self.assertTrue(np.array_equal(info[j],b))
                    for k,arm in enumerate('CMO'):
                        label=level+'.'+arm+'14.'+str(d[j])
                        self.assertEqual(info[j,k+1],rows[j,names.index(label)])
                if sub is not None:
                    self.assertTrue(np.array_equal(sub[:,:4],info[:,:4]))
                    self.assertTrue((sub[:,4:]<=info[:,4:]).all())
                sub=info

    def test_mismatched_shape(self):
        with self.assertRaises(AssertionError):m.bounds([[.3]*19],[[0]*19],[1],0)
        with self.assertRaises(AssertionError):m.bounds([[.3]*7],[[0]*7],[2],0)
        with self.assertRaises(AssertionError):m.bounds([[.3]*7],[[0]*8],[1],0)
        with self.assertRaises(AssertionError):m.bounds([[1.01]*7],[[0]*7],[1],0)
        with self.assertRaises(AssertionError):a.measure([[float('nan')]*7],[0])


if __name__=='__main__':
    unittest.main()
