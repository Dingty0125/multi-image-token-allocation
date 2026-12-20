"""Check the joint flag, grading and fixed orientation constraints without requiring any new data."""
from itertools import product,combinations
import unittest
try:
    import numpy as np
    from analysis import rivals as r
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    np=None


def values(b,c):
    loss=int(b==0)-int(c==0)
    rival=int(c==1)-int(b==1)
    unknown=int(c==2)-int(b==2)
    return (loss,rival,unknown,rival-unknown)


@unittest.skipIf(np is None,'NumPy unavailable')
class TestAttribution(unittest.TestCase):
    def test_perturb(self):
        all_states=np.array(list(product(range(3),repeat=4)))
        x=np.zeros((81,4,2,2),dtype=int)
        x[:,0,1,:]=all_states[:,:2]
        x[:,2,1,:]=all_states[:,2:]
        table=[]
        for a,b,c,d in all_states:
            e=np.asarray(values(a,c))
            t=np.asarray(values(b,d))
            table.append((e,t,e-t))
        lookup=np.stack(table)
        for flags in product((0,1),repeat=4):
            f=np.zeros_like(x,dtype=bool)
            f[:,0,1,:]=flags[:2]
            f[:,2,1,:]=flags[2:]
            z=r.cube(x,f)
            assert z.shape==(81,2,2,3,4,3)
            assert not z[:,0].any() and not z[:,:,1].any()
            np.testing.assert_array_equal(z[:,1,0,:,:,1],lookup)
            keep=np.logical_not(flags)
            for i,states in enumerate(all_states):
                permitted=lookup[np.all(all_states[:,keep]==states[keep],axis=1)]
                self.assertTrue(np.array_equal(z[i,1,0,:,:,0],permitted.min(axis=0)))
                self.assertTrue(np.array_equal(z[i,1,0,:,:,2],permitted.max(axis=0)))

    def test_fixed_orientation(self):
        g=np.random.default_rng(720)
        x=g.integers(0,3,size=(8,4,2,2))
        rows=[]
        for j in range(8):
            rows.append(dict(slot=int(j<3),annotated=0,score=''.join('TRU'[t] for t in x[j].flat),
                             cap=[0]*16,tie=[0]*16))
        v,obs=r.summarize(dict(groups=1,rows=rows))
        self.assertEqual(v['misses'],3)
        candidates=[]
        for count in range(4):
            for wrong in combinations(range(8),count):
                readings=[]
                for j in range(8):
                    a=x[j,:,int(j in wrong)]
                    readings.append(np.array([[values(a[i,w],a[i+2,w]) for w in (0,1)] for i in (0,1)]))
                pts=np.mean(readings,axis=0)
                candidates.append(np.concatenate((pts,pts[:,0:1]-pts[:,1:2]),axis=1).ravel())
                if wrong==(0,1,2):expected=candidates[-1]
        for i,name in enumerate(obs):
            self.assertEqual(float(obs[name][0]),expected[i])
            b=v['bounds'][name]
            self.assertEqual(b['flags'],[expected[i],expected[i]])
            self.assertEqual(b['flags_misses'],[min(s[i] for s in candidates),max(s[i] for s in candidates)])


if __name__=='__main__':
    unittest.main()
