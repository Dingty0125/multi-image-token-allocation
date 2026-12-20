"""Simultaneous sensitivity. Compare the streamed calculation with direct sampling and exact sums."""
from unittest import TestCase,skipIf
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import rank_sensitivity as x


@skipIf(np is None,'NumPy needed for grouped inference')
class RankingStress(TestCase):
    def test_streamed_maxima(self):
        seed=583
        rng=np.random.default_rng(seed)
        a=rng.integers(-8,9,(21,5,3))/8.
        a[:,3,0]=0
        a[:,2,1]=.25
        r,mean,se=x.critical(a,301,seed,17)
        actual=np.random.default_rng(seed).integers(21,size=(301,21))
        direct=a[actual].mean(1)
        self.assertTrue(np.allclose(mean,a.mean(0)))
        self.assertTrue(np.allclose(se,a.std(0)/21**.5))
        z=np.abs(direct-mean)/np.where(se>0,se,1)
        self.assertTrue(np.allclose(z.max(axis=(1,2)),r[:,0]))
        self.assertTrue(np.allclose(z[:,:,0].max(axis=1),r[:,1]))

    def test_aligned_group_counts(self):
        g=np.random.default_rng(2001)
        base=[dict(group=i//8,prompt=i%4,display=i//4%2,slot=i%2,
                   annotated=i//4%2^(i//2%2)^(i%2),same=i//8 in (126,178)) for i in range(1488)]
        def fake(size,name):
            flags={k:g.integers(0,(8 if k in ('cap','tie') else 2),size=(1488,size))==1 for k in x.ri.FIELDS}
            records=[dict(v,**{k:a[i].astype(int).tolist() for k,a in flags.items()}) for i,v in enumerate(base)]
            return dict(name=name,examples=records)
        d=[fake(87,key) for key in x.ri.KEYS]
        h=[fake(114,key) for key in x.mixed.KEYS]
        m=x.assemble(d,h)
        self.assertEqual(len(m),608)
        for kind in ('direct','source'):
            for z in h:
                raw,b=x.mixed.matrices(z,kind,'score')
                for label,v in raw.items():
                    actual=m['score',kind,label]
                    self.assertTrue(np.array_equal(v*8,actual[:,0]))
                    self.assertEqual(actual[:,1:].sum(0).tolist(),b[label])
        h[1]['examples'][0]['slot']=1
        with self.assertRaises(AssertionError):x.assemble(d,h)

    def test_worst_signed_and_flat(self):
        m={}
        g=np.random.default_rng(62)
        table=g.integers(0,2,size=186)
        vals=[np.stack([table+3,table,table+5],1),np.stack([table-4,table-6,table-3],1),
              np.stack([table+5,table-1,table+7],1),np.ones((186,3),int)]
        for grade in ('score','exact'):
            for kind,n in x.SIZES.items():
                for j in range(n):m[grade,kind,str(j)]=vals[j%4]
        a=x.combine(m,draws=10000)
        for grade in a['by_grade'].values():
            for family in grade.values():
                self.assertEqual([family[str(i)]['robust'] for i in range(4)],[1,-1,0,0])
                self.assertEqual([family[str(i)]['direction'] for i in range(4)],[1,-1,1,0])
        self.assertEqual(a['columns'],1824)
        self.assertEqual(a['critical']['first'],a['critical']['full'])
