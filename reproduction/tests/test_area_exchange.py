"""Direct enumeration of anonymous mask exchanges, zero counts and common or independent tie moments."""
from unittest import TestCase,skipIf
from itertools import permutations,combinations,product
from math import comb
from statistics import mean,pvariance
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from rerun import score
    from area_math import matched,common_rectangle,exchange,intersections,moments


@skipIf(np is None,'NumPy needed for finite reassignment')
class AreaExchange(TestCase):
    def test_derangements(self):
        rng=np.random.default_rng(34)
        n=7
        mats=np.eye(n)
        area=rng.integers(1,9,(n,n)).astype(float)
        area/=area.sum(1,keepdims=True)
        for labels in ([0]*n,[0,0,0,1,1,2,3],[0,0,1,1,2,2,2],[0,1,2,3,4,5,6]):
            s=exchange(area,mats,labels)
            keep=[i for i in range(n) if labels.count(labels[i])>1]
            self.assertEqual(s['eligible'],len(keep))
            if not keep:
                self.assertIsNone(s['values'])
                continue
            d=[]
            for p in permutations(keep):
                if all(i!=j and labels[i]==labels[j] for i,j in zip(keep,p,strict=True)):
                    d.append(sum(area[i,j] for i,j in zip(keep,p,strict=True))/len(p))
            self.assertAlmostEqual(s['values']['donor'],mean(d))
            self.assertAlmostEqual(s['values']['own'],mean(area[i,i] for i in keep))
            self.assertEqual(s['donor_pairs'],sum(labels.count(labels[i])-1 for i in keep))
            fix=np.repeat(mats[:1],n,axis=0)
            out=matched(area,dict(G=fix,J=fix,A3=mats),labels)['results']
            self.assertAlmostEqual(out['J']['gap'],0)
            self.assertAlmostEqual(out['A3']['over_G'],out['A3']['gap']+out['A3']['marginal'])

    def test_scalar_bounds(self):
        for v in [[0,0,0,0],[0,0,3,3],[1,2,3,4],[1,-1,0,1,1,-3]]:
            for m in range(len(v)+1):
                obs=[sum(s) for s in combinations(v,m)]
                a,b=moments(v,m)
                self.assertAlmostEqual(mean(obs),a)
                self.assertAlmostEqual(pvariance(obs),b)

    def test_common_and_independent(self):
        y=np.array([[1.,0,0,1,1],[2.,0,0,1,0],[0,0,0,1,2]])/3
        for m in range(5):
            s=common_rectangle(y,[1,2,3,4],m)
            choices=list(combinations([1,2,3,4],m))
            same=[float(y[:,[0,*q]].sum()/3) for q in choices]
            apart=[sum(float(y[i,[0,*q]].sum()) for i,q in enumerate(chosen))/3
                   for chosen in product(choices,repeat=3)]
            self.assertAlmostEqual(mean(same),mean(apart))
            self.assertAlmostEqual(s['expected'],mean(same))
            self.assertAlmostEqual(s['common_sd']**2,pvariance(same))
            self.assertAlmostEqual(s['independent_sd']**2,pvariance(apart))
            self.assertEqual(s['zero_masks'],comb(2,m))
            self.assertEqual(s['zero_sites'],2)
            if m<=2:self.assertAlmostEqual(s['fraction_equal_G'],same.count(min(same))/len(same))
            else:self.assertIsNone(s['fraction_equal_G'])
        t=common_rectangle(y,[3,1,2,4],1)
        self.assertEqual(t['zero_masks'],2)
        self.assertFalse(t['zero_additions_G'])
        self.assertIsNone(t['fraction_equal_G'])

    def test_exact_border_and_clipping(self):
        def quad(x,y,u,v):return [[x,y],[x,v],[u,v],[u,y]]
        item=dict(size=[448,672],rect=[0,0,448,672],boxes=[quad(-2,0,28,28),quad(27,27,29,29)])
        x,d=intersections(item)
        self.assertEqual({i:v/d for i,v in enumerate(x) if v},{0:785/784,1:1/784,16:1/784,17:1/784})
        item=dict(size=[112,224],rect=[56,0,392,672],boxes=[quad(0,0,28,28)])
        x,d=intersections(item)
        self.assertEqual({i for i,v in enumerate(x) if v},{j+16*i for i in range(3) for j in range(2,5)})
        self.assertEqual(sum(x),9*d)
