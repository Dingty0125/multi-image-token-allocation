from itertools import product, permutations
import unittest
import numpy as np
from analysis import channel_policy as c


def flags(x,first,any_step):
    return np.stack([x,np.where(first,0,x),np.where(first,1,x),
                     np.where(any_step,0,x),np.where(any_step,1,x)],axis=-1)


class Channel(unittest.TestCase):
    def test_corners(self):
        self.assertEqual(c.cell(0,0),8)
        self.assertEqual(c.cell(1,1),0)
        self.assertEqual(c.cell(2,2),4)
        with self.assertRaises(AssertionError):c.cell(3,0)
        for p in permutations(range(4)):
            if any(i==j for i,j in enumerate(p)):continue
            if not all(p[j]==i for i,j in enumerate(p)):
                with self.assertRaises(AssertionError):c.law(p)
            else:self.assertIn(p,c.PAIRINGS)
        with self.assertRaises(AssertionError):c.check_law(np.ones((4,4))/16)

    def test_directions(self):
        rng=np.random.default_rng(301)
        x=rng.random((4,9))
        inp=flags(x[...,None],False,False)
        for p in product((0,1),repeat=4):
            q=tuple(reversed(p))
            tab,levels=c.evaluate(p,q,inp)
            for k in c.TERMS:
                self.assertAlmostEqual(np.ptp(tab[c.TERMS.index(k)]),0)
            h=np.array([1-p[i^1] for i in range(4)])
            across=np.array([1-(p[i^2]+p[i^3])/2 for i in range(4)])
            f=(h-across)/8
            det=x[:,8]-x[:,0]
            sep=x[:,6]-x[:,2]
            n=np.ptp(x.reshape(4,3,3),axis=-1).max(1)
            self.assertAlmostEqual(levels['U_W'][0],abs(f)@n)
            self.assertAlmostEqual(tab[0,0,0],f@det-abs(f)@n)
            self.assertAlmostEqual(tab[6,0,0],f@sep)
            self.assertAlmostEqual(tab[5,0,0],f@(det-sep)/2)
            self.assertAlmostEqual(tab[4,0,0],f@(det+sep)/2)
            self.assertAlmostEqual(tab[8,0,0],f@(x[:,5]-x[:,3]))
            for u in ('11','10','01','C','M','oppose','B','ShortM'):
                want=[]
                for mode,keys in [('H',(1,)),('G',(2,3))]:
                    nums=[]
                    for bit in keys:
                        for i in range(4):
                            for j in (i,i^bit):
                                indices={'11':(p[i],p[i]),'10':(p[i],p[j]),'01':(p[j],p[i]),
                                         'C':(p[i],2),'M':(2,p[i]),'oppose':(p[i],1-p[i]),
                                         'B':(2,2),'ShortM':(2,q[j])}
                                a,b=indices[u]
                                nums.append(x[j,3*{0:2,1:0,2:1}[a]+{0:2,1:0,2:1}[b]])
                    want.append(sum(nums)/len(nums))
                    self.assertAlmostEqual(levels[mode+'.'+u][0],want[-1])
                if u in ('11','10','01','C','M'):
                    k='D'+u if u[0].isdigit() else 'D_'+u
                    self.assertAlmostEqual(tab[c.TERMS.index(k),0,0],want[0]-want[1])
            mirror=c.evaluate(tuple(1-a for a in p),tuple(1-a for a in q),inp[:,::-1])[0]
            c.near(mirror,tab)
            if len(set(p))==1:c.near(tab,0)

    def test_sharp_box(self):
        rng=np.random.default_rng(517)
        for _ in range(60):
            x=rng.integers(3,size=9)/2
            mask=rng.permutation(9)
            fl=[np.isin(mask,range(k)) for k in (2,4)]
            box=flags(x,*fl)[:,None,:]
            for direction in (-1,1):
                a,_=c.residual(box,direction)
                for i,m in enumerate(fl):
                    y=x.copy()
                    cand=[]
                    for z in product([0,.5,1],repeat=int(sum(m))):
                        y[m]=z
                        cand.append((y[8]-y[0])*direction-max(np.ptp(y.reshape(3,3),axis=1)))
                    c.near(a[0,1+2*i:3+2*i],[min(cand),max(cand)])

    def test_maximum(self):
        for p in product((0,1),repeat=4):
            v,w,f,T=c.design(p,p)
            c.near(f,[(1-p[i^1]-(2-p[i^2]-p[i^3])/2)/8 for i in range(4)])
            sign=np.sign(f)
            y=np.zeros((4,9,2))
            y[sign>0,6:,0]=1
            y[sign<0,:3,0]=1
            for j in range(4):
                k=slice(2,9,3) if sign[j]>0 else slice(0,9,3)
                y[j,k,1]=1
            score,means=c.evaluate(p,p,flags(y,False,False))
            self.assertAlmostEqual(score[0,0,0],sum(abs(f)))
            self.assertAlmostEqual(score[0,1,0],0)
            c.near(means['U_W'],[0,sum(abs(f))])

    def test_all_choices(self):
        rng=np.random.default_rng(304)
        A=list(product((0,1),repeat=4))
        y=rng.random((4,9,4))
        masks=rng.random(y.shape)
        dat=flags(y,masks<.2,masks<.45)
        for p,q in product(A,A):
            _,_,f,delta=c.design(p,q)
            scores=c.linear_box(delta,dat)
            self.assertTrue(np.all(scores[...,1]<=scores[...,0]+1.e-12))
            self.assertTrue(np.all(scores[...,2]>=scores[...,0]-1.e-12))
            self.assertTrue(np.all(scores[...,3]<=scores[...,1]+1.e-12))
            self.assertTrue(np.all(scores[...,2]<=scores[...,4]+1.e-12))
        for k in range(12):
            a,b,c1=[c.evaluate(A[k],A[-k-1],dat,m)[0] for m in ('G','G1','G2')]
            c.near(a[:,:,0],(b[:,:,0]+c1[:,:,0])/2)

