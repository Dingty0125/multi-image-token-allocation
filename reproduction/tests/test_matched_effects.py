import itertools
import unittest
from pathlib import Path

try:
    import numpy as np
    from analysis import matched_effects as effects
    from analysis import panels,rates
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    np=None


@unittest.skipIf(np is None,'Requires NumPy')
class TestMatchedEffects(unittest.TestCase):
    def test_identities(self):
        grid=np.array(list(itertools.product([0.,.25,.8,1.],repeat=4)))
        out=effects.design(grid)
        assert out.shape==(len(grid),9)
        for x,z in zip(grid,out,strict=True):
            b,m,c,o=x
            self.assertAlmostEqual(z[0],o-b)
            self.assertAlmostEqual(z[1],m-c)
            self.assertAlmostEqual(z[6],(z[0]-z[1])/2)
            self.assertAlmostEqual(z[7],(z[0]+z[1])/2)
            self.assertAlmostEqual(z[8],z[3]-z[2])
            self.assertAlmostEqual(z[8],z[5]-z[4])

    def test_resampling(self):
        m=np.random.default_rng(7).random((37,45))
        u=effects.bootstrap_counts(37,np.random.default_rng(87),837)@m
        v=panels.resample(m,np.random.default_rng(87),837)
        self.assertTrue(np.allclose(u,v,rtol=0,atol=1e-12))

    def test_ordinary(self):
        for tag in 'hcd':
            src=rates.read(rates.DATA/f'k{tag}eval3.json.gz')
            for field in ('score','exact'):
                u=effects.generate(src,field)
                self.assertEqual(u.shape,(src['groups'],9,9))
                self.assertTrue(np.allclose(u[:,-1],u[:,3:7].mean(1)))
                self.assertTrue(np.allclose(u[:,-2],u[:,:4].mean(1)))

    def test_signs(self):
        z={d+'.'+m+'.'+l+'.'+t:{} for d in effects.DOMAINS for m in effects.READERS
           for l in effects.LEVELS for t in effects.EFFECTS}
        self.assertEqual(len(z),486)
        self.assertEqual(effects.identify(z)['neither_negative'],54)
        for x in ('photo','mp'):z[x+'.3.n3.O-B']=dict(sim_lo=.001)
        z['photo.3.n3.M-C']=dict(sim_lo=.3)
        z['mp.3.n3.M-C']=dict(sim_hi=-.1)
        z['photo.3.n3.O-M']=dict(sim_hi=-.01)
        self.assertEqual(effects.identify(z)['negative_locations'],[])
        z['photo.3.n3.C-B']=dict(sim_hi=-.04)
        result=effects.identify(z)
        self.assertEqual(result['negative_locations'],['photo.3.n3'])
        self.assertEqual(result['opposing_preferences'],[dict(reader='3',level='n3',M='photo',C='mp')])

if __name__=='__main__':unittest.main()

