"""Small physical-order, interval and nonlinear dependence checks."""
from itertools import product
from unittest import TestCase,skipIf
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import same_pages as p, orientation as arm
    from rerun import same_pages as q


@skipIf(np is None,'NumPy required')
class TwoActions(TestCase):
    def test_physical(self):
        grid=dict(main=list(range(13)),ordinary=list(range(100,105)),controls=dict(equal=-1))
        self.assertEqual(q.answers(grid),[101,4,-1,102,100,103,104,8,0,9,10,5,3,7,1,11,12])

    def test_all_targets(self):
        x=arm.values([1.,0.])[:,None,:]
        y=1-x
        h=np.array([[1,0],[0,1]])
        z=arm.gallery(x,y,x,h,np.array([0,1]))
        np.testing.assert_allclose(z['effects'][:,0,:,0],[[.5,.5,1.,.5,.5,.5],[-.5,-.5,-1.,-.5,.5,-.5]])
        self.assertEqual(z['delta'][0,0],2.)
        np.testing.assert_allclose(z['mass'],[0.,1.,0.])
        np.testing.assert_allclose(z['categories'][:,:,0],[[0,1,0],[0,-1,0]])

    def test_singleton_flag(self):
        r=np.array([[[.5,0.,1.]]])
        z=arm.gallery(r,r,r,np.array([[1,1]]),np.array([2]))
        np.testing.assert_allclose(z['effects'][0,0,4],0.)
        np.testing.assert_allclose(z['effects'][0,0,3],[0.,-1.,0.])
        np.testing.assert_allclose(z['delta'],0.)
        np.testing.assert_allclose(z['mass'],0.)

    def test_nonlinear(self):
        ranges=[(l,u) for l in (-1.,-.5,0.,.5,1.) for u in (-1.,-.5,0.,.5,1.) if l<=u]
        box=np.asarray(list(product(ranges,repeat=3)))
        lo,hi=box.transpose(2,1,0)
        z=np.stack(((lo+hi)/2,lo,hi),axis=-1)
        endpoints=np.array([np.where(np.array(mask)[:,None],lo,hi) for mask in product((0,1),repeat=3)])
        expected=np.maximum(endpoints,0.).mean(1)-np.maximum(endpoints.mean(1),0.)
        b=arm.capacity(z)
        np.testing.assert_allclose(b[:,1],expected.min(0),atol=1.e-12)
        np.testing.assert_allclose(b[:,2],expected.max(0),atol=1.e-12)
        for h in product((0,1),repeat=3):
            h=np.array(h)[:,None]
            x=np.minimum(arm.linear(h,z).mean(0),arm.linear(h-1,z).mean(0))
            v=(endpoints*h).mean(1)-np.maximum(endpoints.mean(1),0.)
            np.testing.assert_allclose(x[:,1],v.min(0),atol=1.e-12)
            np.testing.assert_allclose(x[:,2],v.max(0),atol=1.e-12)

    def test_shared_terms(self):
        a=np.array([[[.3,0.,1.]],[[.4,.4,.4]],[[.8,0.,1.]]])
        b=arm.values(np.array([[.8],[.2],[.5]]))
        h=np.array([[0,0],[1,1],[0,0]])
        z=arm.gallery(a,b,b,h,np.array([0,1,1]))
        self.assertGreater(z['effects'][0,0,2,2],z['effects'][0,0,2,1])
        np.testing.assert_allclose(z['delta'],0.)
        np.testing.assert_allclose(z['effects'][0],z['effects'][1])
        z=arm.gallery(a,b,b,np.array([[1,0],[1,0],[1,0]]),np.array([0,1,1]))
        np.testing.assert_allclose(z['delta'],0.)

    def test_five(self):
        rng=np.random.default_rng(77)
        a=arm.values(rng.random((3,1,5)))
        flags=[(0,0),(1,1),(0,1),(1,4),(2,3)]
        for i,j in flags:a[i,0,j,1:]=[0.,1.]
        choice=np.array([0,1,4])
        core=arm.five(a,choice)[0]
        y=[]
        for bits in product((0.,1.),repeat=len(flags)):
            b=a[:,0,:,0].copy()
            for (i,j),v in zip(flags,bits,strict=True):b[i,j]=v
            y.append(b[range(3),choice].mean()-b.mean(axis=0).max())
        np.testing.assert_allclose(core[1:],[min(y),max(y)])

    def test_source_merge(self):
        rows=[dict(small=0,large=0,gallery=0,input=0,target=i) for i in (0,1)]
        rows+=[dict(small=1,large=0,gallery=0,input=1,target=0)]
        bank=arm.values(np.zeros((3,3,17)))
        bank[0,0,3]=[1.,0.,1.]
        bank[1,0,3]=[0.,0.,0.]
        x,y,c,h,lab,*_=p.design(rows,[[0,1],[2]],bank)
        np.testing.assert_allclose(x[0,0],[.5,.5,.5])
        np.testing.assert_allclose(x[0,1],[.5,0.,.5])
        np.testing.assert_allclose(lab,[2,0])
        self.assertEqual(h[0].tolist(),[1,1])
        rows[1]['large']=1
        with self.assertRaises(AssertionError):p.design(rows,[[0,1],[2]],bank)

    def test_conditional_resampling(self):
        m=p.M
        eligible=np.array(([1.,.5,0.]*58)[:173])
        z=np.zeros((173,2,m,6,3))
        z[:,0,:,2]=.2*eligible[:,None,None]
        z[:,1,:,2]=.3*eligible[:,None,None]
        v=p.inference(dict(effects=z,delta=z[:,0,:,2]-z[:,1,:,2]),eligible,True)
        self.assertEqual(len(v['scores']),284)
        self.assertAlmostEqual(v['scores']['page.small.other']['est'],.2)
        self.assertAlmostEqual(v['scores']['page.difference']['est'],-.1)
        self.assertNotIn('sim_lo',v['scores']['page.small.other'])
        self.assertIsNone(v['critical'])
