"""Independent effects and order checks for the four isometric rules. No raw answers required."""
from unittest import TestCase,skipIf
from itertools import product
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import grid_ties as x
    from rerun.grid_ties import geometry,orders


@skipIf(np is None,'NumPy needed for positional and pairing checks')
class GridTies(TestCase):
    def test_all_prefixes(self):
        a=orders()
        self.assertEqual([v[0] for v in a.values()],[183,184,199,200])
        g=np.arange(384).reshape(24,16)
        for t,z in zip(x.RANKS,[g,g[:,::-1],g[::-1],g[::-1,::-1]],strict=True):
            p=z.reshape(-1)[a['G']]
            self.assertEqual(p.tolist(),a[t])
            # Cover radii at every prefix evaluated on all sites in the original frame.
            cells=g.reshape(-1)
            dist=(cells[None,:]//16-p[:,None]//16)**2+(cells[None,:]%16-p[:,None]%16)**2
            sizes=np.minimum.accumulate(dist,axis=0).max(1)
            if t=='G':old=sizes
            self.assertTrue(np.array_equal(old,sizes))
        self.assertEqual(sum(i<192 for i in a['G'][:192]),134)
        self.assertEqual(len(set(a['G'][:192])-set(a['V'][:192])),106)
        low,high=geometry()
        for i,(u,v) in enumerate(zip(low['images'],high['images'],strict=True)):
            self.assertTrue(set(u)<set(v))
            self.assertEqual(sum(j<384 for j in u),[48,84,12][i%3])
            self.assertEqual(sum(j<384 for j in v),[192,336,48][i%3])

    def test_lookup_and_paired_identity(self):
        q=[]
        for i in range(8):
            q.append(dict(slot=i%2,score=list(range(108)),cap=[0]*108,tie=[0]*108))
        sel=x.selection(dict(examples=q),'score')
        for (k,t,a),v in sel.items():
            for i,z in enumerate(v):
                want=f'{k}.{t}.{a}'+('' if a=='B' else str(i%2))
                self.assertEqual(x.COLS[z[0]],want)
                self.assertTrue(np.all(z==z[0]))
        for k in x.DIRECT:
            w,t,a=k.split('.')
            self.assertEqual(x.native(k),('n4' if w=='384' else 'n1')+'.'+t+'.'+a)

    def test_all_rules(self):
        rng=np.random.default_rng(1966)
        keys={(k,t,a) for t in x.RANKS+('S',) for k in x.WIDTHS+x.TIMES for a in 'BMCO'}
        raw={k:rng.integers(2,size=1488) for k in sorted(keys,key=str)}
        values={k:np.stack([v]*3,axis=1) for k,v in raw.items()}
        for family,(n,seed) in x.FAMILY.items():
            combined={}
            for name,coef in x.specifications(family).items():
                res=x.contributions(values,coef)
                if family=='ordinary':
                    arm,which,term=name.split('.')
                    def score(t,k):return raw[k,t,arm]
                    lo,hi=96,384
                else:
                    which,term=name.split('.')
                    def score(t,k):return raw[k,t,'M']-raw[k,t,'C']
                    lo,hi=('n1' if term.startswith('native') else 'f1'),'n4'
                def op(t):
                    if term.endswith('change'):return score(t,hi)-score(t,lo)
                    return score(t,hi if term=='high' else lo)
                g,h,v,b,s=[op(t) for t in 'GHVXS']
                y=dict(G=g,H=h,V=v,X=b,Vt=(v+b-g-h)/2,Hz=(h+b-g-v)/2,I=b-v-h+g,P=v-g)
                y['S-mean']=s-(g+h+v+b)/4
                self.assertTrue(np.array_equal(res[:,0]/32,y[which].reshape(186,8).mean(1)))
                self.assertTrue((res==res[:,:1]).all())
                for m in '37':combined[m+'.'+name]=res
            report=x.assess(combined,family,False)
            self.assertEqual(report['seed'],seed)
            self.assertEqual(len(report['scores']),n)
            for k,rec in report['scores'].items():
                self.assertEqual(rec['net_num']/5952,rec['est'])

    def test_uncertainty_includes_each_completion(self):
        rng=np.random.default_rng(47)
        for family,target in [('ordinary','O.Vt.change'),('source','S-mean.change'),('source','P.native_change')]:
            spec=x.specifications(family)[target]
            sample={k:np.repeat(rng.integers(2,size=(8,1)),3,axis=1) for k in spec}
            sites=list(spec)[:6]
            for j,key in enumerate(sites):sample[key][j,1:]=[0,1]
            bounds=x.contributions(sample,spec)[0]
            realized=[]
            for bits in product((0,1),repeat=len(sites)):
                items={k:v[:,0].copy() for k,v in sample.items()}
                for j,key in enumerate(sites):items[key][j]=bits[j]
                realized.append(sum(v.sum()*spec[k] for k,v in items.items()))
            self.assertEqual(bounds[1],min(realized))
            self.assertEqual(bounds[2],max(realized))

    def test_disagreement_by_direction(self):
        rows=[]
        for i in range(8):
            v=[0]*len(x.COLS)
            v[x.INDEX['96.G.O0']]=int(i<4)
            v[x.INDEX['n1.G.O0']]=int(i<2 or i==5)
            v[x.INDEX['n1.G.O1']]=int(i==7)
            delta=[int(v[x.INDEX[k]]!=v[x.INDEX[x.native(k)]]) for k in x.DIRECT]
            rows.append(dict(slot=i%2,score=v,changes=dict(score=delta)))
        result=x.directions(rows,'score')
        self.assertEqual(result['by_row']['96.G.O0'],dict(neither=3,split_only=1,direct_only=2,both=2))
        self.assertEqual(result['predicted']['96.G.O'],dict(neither=5,split_only=1,direct_only=1,both=1))
        for i,r in enumerate(rows):
            prev=[int(k=='96.G.O0' and i in (0,1,4)) for k in x.REPEAT+x.REPLAY]
            r['changes']['score']+=[int(r['score'][x.INDEX[k]]!=q) for k,q in zip(x.REPEAT+x.REPLAY,prev,strict=True)]
        old=x.old_control(rows,'score')
        self.assertEqual(old['96.G.O0'],dict(neither=3,earlier_only=1,current_only=2,both=2))
        rows[1]['changes']['score'][0]=1
        with self.assertRaises(AssertionError):x.directions(rows,'score')

    def test_signs_are_unchanged_by_quarter_units(self):
        rng=np.random.default_rng(137)
        a=rng.integers(-6,7,size=(186,4))
        labels=['a','b','c','d']
        got=x.flip(4*(a/32),labels,137,303)
        r=np.random.default_rng(137).integers(2,size=(303,186))*2-1
        p=(1+(abs(r@a)>=abs(a.sum(0))).sum(0))/304
        self.assertTrue(np.array_equal(p,list(got['p'].values())))
