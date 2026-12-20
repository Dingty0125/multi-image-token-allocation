"""Analytic fixtures and failure conditions for ranking-dependent recovery."""
import unittest
from itertools import product
import numpy as np
from analysis import rank_recovery as r


class Checks(unittest.TestCase):
    def test_sign(self):
        z=np.zeros((3,3,4,6),int)
        z[:,:,3]=1
        z[0,0,2,0]=1
        z[0,2,1,0]=1
        z[0,0,0,1]=1
        z[0,2,1,1]=1
        z[0,2,0,2]=1
        z[0,0,2,2]=1
        z[1,0,1,0]=1
        z[1,2,2,0]=1
        z[2,2,3]=0
        m,p=r.describe(z,z*0)
        d=m['RR']['changes']['fixed']
        self.assertEqual(d,dict(common=4,shared=2,others=2,net=4,forward=1,reverse=0))
        self.assertEqual(p['RR-SS.fixed'],dict(common=4,shared=4,rest=2,net=6))
        self.assertEqual(p['RR-GG.fixed'],dict(common=0,shared=0,rest=4,net=4))
        self.assertIsNone(m['GG']['levels']['n4']['r'])
        values,b=r.terms('7',z,z*0)
        self.assertEqual(values['7.RR-SS.fixed'].tolist(),[4,1,1,0,0,0])
        self.assertEqual(b['7.RR-SS.fixed'],dict(lower=6,upper=6))

    def test_every_flag_pattern(self):
        bits=np.array(list(product((0,1),repeat=8)),dtype=int)
        y=bits[:,:4].T[None,None]
        f=bits[:,4:].T[None,None]
        lo,hi=r.extrema(y,f)
        for i,row in enumerate(bits):
            v=[(1-b)*o*(m-c) for b,m,c,o in product(*[[0,1] if t else [x]
               for x,t in zip(row[:4],row[4:],strict=True)])]
            self.assertEqual((lo[0,0,i],hi[0,0,i]),(min(v),max(v)))

    def test_constant_and_pair_draws(self):
        data={'a':np.arange(r.SIZE)%11,'b':np.ones(r.SIZE,dtype=int)}
        q,d=r.bands(data,{},1000)
        self.assertIsNone(d['b']['high'])
        self.assertFalse(d['b']['active'])
        self.assertEqual(d['b']['estimate'],1)
        rng=np.random.Generator(np.random.PCG64(r.SEED))
        x=data['a'].reshape(186,8).mean(1)
        a=rng.choice(x,(1000,186)).mean(1)
        self.assertAlmostEqual(d['a']['sd'],np.std(x)/np.sqrt(186))
        self.assertAlmostEqual(q,np.sort(np.abs(a-x.mean())/d['a']['sd'])[949])


if __name__=='__main__':unittest.main()
