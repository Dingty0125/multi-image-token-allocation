"""Orientation, shared families and sharp error budgets in the per-image priority test."""
import unittest
from itertools import product
from math import comb
try:
    import numpy as np
    from analysis import mixed as x
except ModuleNotFoundError:np=None


@unittest.skipIf(np is None,'NumPy needed for paired panels')
class MixedCheck(unittest.TestCase):
    def test_policy_indices(self):
        self.assertEqual(len(set(x.COLS)),114)
        for k in (96,384,'n1','f1','n4'):
            for rank in ('SS','SG','GS','GG'):
                for arm in ('BO' if isinstance(k,int) else 'BMCO'):
                    for slot in range(2):
                        i=x.index(k,rank,arm,slot)
                        r=f'{k}.'+(rank[::-1] if slot else rank)+'.'+arm
                        self.assertEqual(x.COLS[i],r+('' if arm=='B' else str(slot)))
                        self.assertEqual((i in range(84)),not isinstance(k,int))
        self.assertEqual(x.COLS[x.index(96,'SG','B',1)],'96.GS.B')
        self.assertEqual(x.COLS[x.index('n4','SG','C',1)],'n4.GS.C1')
        self.assertNotEqual(x.index(384,'SG','B',1),x.index(384,'SG','B',0))
        with self.assertRaises(AssertionError):x.index(384,'one','G',0)
        self.assertEqual(x.COLS[x.index(96,'one','G',1)],'96.G1')

    def test_budget_is_sharp(self):
        rng=np.random.default_rng(126)
        n=7
        for i in range(40):
            a=rng.integers(-1,2,n)
            b=rng.integers(-1,2,n)
            mask=rng.integers(0,2,n).astype(bool)
            y=x.route_sensitivity(a,b,mask)
            bounds={}
            baseline=np.where(mask,b,a)
            flip=np.where(mask,a,b)
            for j in range(n+1):
                vals=[int(np.where(row,flip,baseline).sum()) for row in product((0,1),repeat=n) if sum(row)<=j]
                self.assertEqual(len(vals),sum(comb(n,k) for k in range(j+1)))
                bounds[j]=[min(vals),max(vals)]
            self.assertEqual(y['break_at'],next((j for j in bounds if bounds[j][0]<=0),None))
            for k,v in y['bounds'].items():self.assertEqual(bounds[int(k)],v)
            if y['crossing'] is not None:
                q=y['crossing']
                self.assertAlmostEqual(0.,(1-q)*a.sum()+q*b.sum())

    def test_families(self):
        self.assertEqual(len(x.cells()),67)
        self.assertEqual([len(x.contrast_table(k)) for k in x.SIZE],[22,35,16])
        for k in (96,384):
            self.assertEqual(len(x.ordinary_pairs(k)),12 if k==96 else 10)
        self.assertEqual(len(x.links('mxsm3')),42+2+24)
        self.assertEqual(len(x.links('mxsm7')),21+2+24)
        a=x.contrast_table('source')
        for s in ('low','high','change'):
            for tag in ('SG','GS','GG'):
                self.assertEqual(a[tag+'-SS.'+s],a[tag+'.'+s]|{k:-v for k,v in a['SS.'+s].items()})
            self.assertEqual(a['SG-GS.'+s],a['SG.'+s]|{k:-v for k,v in a['GS.'+s].items()})
            d={}
            for tag,sign in [('GG',1),('GS',-1),('SG',-1),('SS',1)]:
                d.update({k:sign*v for k,v in a[tag+'.'+s].items()})
            self.assertEqual(d,a['interaction.'+s])

    def test_dual(self):
        zeros=[0]*114
        rows=[]
        for i in range(1488):
            hit=zeros[:]
            g,j=divmod(i,8)
            s=(j//4)^((j//2)%2)^(j%2)
            hit[x.index(384,'SG','B',s)]=1
            rows.append(dict(score=hit,exact=hit,display=j//4,prompt=j%4,slot=s,annotated=s,
                      group=g,same=g in (126,178),other=zeros,literal_other=zeros,invalid=zeros,
                      first=zeros,tie=zeros,cap=zeros))
        z=dict(name='mxtrain3',examples=rows)
        w=x.select(z)
        opp=x.select(z,'reversed')
        result=x.explanation(z,w,opp,'score')
        self.assertEqual(result['direction']['384.BSG-BGS']['coin'],0)
        self.assertEqual(result['direction']['384.BSG-BGS']['break_at'],744)
        cols,b=x.matrices(z,'direct','score',w)
        self.assertEqual(b['3.384.BSG-BSS'],[1488,1488])
        np.testing.assert_array_equal(cols['3.384.BSG-BSS'],np.ones(186))
        rival,h=x.matrices(z,'rival','score',w)
        self.assertEqual(h['3.384.BSG-BSS.correct'],[1472,1472])
        self.assertEqual(h['3.384.BSG-BSS.other'],[0,0])
        w[384,'SG','B']['tie'][1]=1
        w[384,'SS','B']['cap'][7]=1
        self.assertEqual(x.matrices(z,'direct','score',w)[1]['3.384.BSG-BSS'],[1486,1488])

    def test_data(self):
        for key in x.KEYS:
            file=x.DATA/(key+'.json.gz')
            if file.exists():
                z=x.read(file);x.reconcile(z)
                self.assertEqual(x.summary(z)['traces'],169632)


if __name__=='__main__':unittest.main()
