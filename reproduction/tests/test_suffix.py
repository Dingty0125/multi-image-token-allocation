"""Coverage certificates, exact page order, native controls and inference on synthetic records."""
from unittest import TestCase,skipIf
from fractions import Fraction
from itertools import product
from math import comb
from analysis import plateau
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import suffix as x
    from rerun.suffix import geometry,orders,design
    from mixed_design import design as mixed


class Lattice(TestCase):
    def test_certificate(self):
        report=plateau.report()
        c=report['cord'];d=report['documents']
        self.assertEqual(c['prefix'],123)
        self.assertEqual(c['anchors'],(183,383,368))
        self.assertEqual(c['tiled_cover'],96)
        self.assertEqual(c['sizes']['192']['masks'],comb(261,69))
        self.assertEqual(c['sizes']['336']['masks'],comb(261,48))
        self.assertEqual(d['prefix'],247)
        self.assertEqual(d['sizes']['384']['masks'],comb(521,137))
        self.assertEqual(report['exhaustive'],dict(grids=5,prefixes=346,pairs=5128))

    def test_maximizers(self):
        self.assertEqual(plateau.bounds([2,-1,0,-2],[0],2),(0,2,Fraction(1)))
        self.assertEqual(plateau.bounds([1,2,3],[2,1,0],3),(6,6,6))
        with self.assertRaises(AssertionError):plateau.bounds([1,2,3],[1,1],2)
        with self.assertRaises(AssertionError):plateau.history(2,2,[0,1,2,3])
        with self.assertRaises(AssertionError):plateau.history(2,2,[1,2,0,3])
        self.assertEqual(plateau.history(2,2,[0,3,2,1])[1],2)


@skipIf(np is None,'NumPy needed for response checks')
class Suffix(TestCase):
    def test_inputs(self):
        w=np.random.default_rng(855).integers(100,size=(2,384)).tolist()
        a,b=(geometry([design(y)],y,mixed(y)) for y in (w,w[::-1]))
        fixed,unused,g,j=orders()
        for i,key in enumerate(x.LABELS):
            other=key[::-1] if len(key)==2 else key[:-1]+str(1-int(key[-1]))
            mask=a['images'][i]
            self.assertEqual(sorted((h+384)%768 for h in mask),b['images'][x.LABELS.index(other)])
            if key=='SS':continue
            for side in (0,1):
                selected={h%384 for h in mask if h//384==side}
                rank=key[side] if len(key)==2 else key[0]
                n=len(selected)
                if n==48:
                    self.assertEqual(selected,set(fixed[:48]))
                    continue
                self.assertLessEqual(set(fixed),selected)
                if rank=='G':self.assertEqual(selected,set(g[:n]))
                elif rank=='J':self.assertEqual(selected,set(j[:n]))
                else:
                    order=tuple(sorted(unused,key=lambda i:(-w[side][i],i)))
                    self.assertEqual(selected,set(fixed+order[:n-123]))
                    self.assertEqual(plateau.history(24,16,fixed+order)[1],123)
        a['images'][11][0]+=1
        with self.assertRaises(AssertionError):geometry([a],w,mixed(w))
        with self.assertRaises(AssertionError):geometry([design(w)],w,mixed(w[::-1]))

    def test_two_display_orders(self):
        ex=dict(examples=[dict(slot=i%2,score=list(range(28)),cap=[0]*28,tie=[0]*28) for i in range(8)])
        selected=x.selection(ex,'score')
        for j in range(8):
            for key in x.LABELS[:9]+('SS',):
                row=x.INDEX['384.'+(key if j%2==0 else key[::-1])+'.B']
                self.assertEqual(selected[key][j].tolist(),[row]*3)
            for t in x.BANKS:
                row=x.INDEX['384.'+t+t+'.O'+str(j%2)]
                self.assertEqual(selected[t+'O'][j,0],row)
                for mode in 'BMCO':
                    tag=mode if mode=='B' else mode+str(j%2)
                    val=selected['split.'+t+mode][j,0]
                    self.assertEqual(x.COLS[val],f'n4.{t+t}.{tag}')

    def test_estimands(self):
        rng=np.random.default_rng(4242)
        keys=set().union(*(set(t) for name in x.FAMILY for t in x.specifications(name).values()))
        y={k:rng.integers(2,size=1488) for k in sorted(keys)}
        vals={k:np.stack([s,s,s],axis=1) for k,s in y.items()}
        for name,(n,seed) in x.FAMILY.items():
            all_rows={}
            effects={'D0':y['low.M']-y['low.C'],'DG':y['split.GM']-y['split.GC'],
                     'DA':y['split.AM']-y['split.AC'],'MA-MG':y['split.AM']-y['split.GM'],
                     'CA-CG':y['split.AC']-y['split.GC']}
            for t in ('DA-D0','DG-D0','DA-DG'):effects[t]=effects[t[:2]]-effects[t[3:]]
            self.assertTrue(np.array_equal(effects['DA-DG'],effects['MA-MG']-effects['CA-CG']))
            for key,coeff in x.specifications(name).items():
                if name=='ordinary':
                    left,right=key.split('-')
                    diff=y[left]-y[right]
                else:diff=effects[key]
                order=x.contributions(vals,coeff)
                self.assertTrue(np.array_equal(order[:,0],diff.reshape(-1,8).sum(1)))
                self.assertTrue((order==order[:,:1]).all())
                for m in '37':all_rows[m+'.'+key]=order
            rep=x.assess(all_rows,name,False)
            self.assertEqual((rep['seed'],len(rep['scores'])),(seed,n))
            for v in rep['scores'].values():self.assertEqual(v['net_num']/1488,v['est'])

    def test_bounds_and_cancellation(self):
        for kind,label in [('ordinary','AG-GA'),('source','DA-DG'),('source','DG-D0')]:
            terms=x.specifications(kind)[label]
            if label=='DA-DG':self.assertFalse(any(t.startswith('low.') for t in terms))
            values={key:np.zeros((8,3),dtype=int) for key in terms}
            for j,key in enumerate(terms):values[key][j]=[j%2,0,1]
            pred=x.contributions(values,terms)[0]
            possible=[sum(a*b for a,b in zip(bits,terms.values(),strict=True))
                      for bits in product([0,1],repeat=len(terms))]
            self.assertEqual((pred[1],pred[2]),(min(possible),max(possible)))

    def test_signed_reference(self):
        from collections import Counter
        from rerun.suffix import compare_both
        def answer(k):return dict(pred=str(k),generated=1,tokens=[2])
        def grade(v):return int(v),int(v in ('1','2')),int(v=='1')
        for label in ('triple','combined'):
            stat={'exceptions':[],label:Counter()}
            for a,b in [(2,0),(1,2),(0,1),(0,1),(0,0)]:
                compare_both(stat,label,answer(a),answer(b),True,1.,[0],grade)
            r=stat[label]
            self.assertEqual(r['comparisons'],5)
            for tag in ('grade','exact'):
                self.assertEqual([r[tag],r[tag+'_direct_only'],r[tag+'_split_only']],[3,2,1])

    def test_ordered_disagreement(self):
        rows=[]
        for i in range(8):
            y=[0]*28
            y[x.INDEX['384.GG.O0']]=int(i<4)
            y[x.INDEX['n4.GG.O0']]=int(i<2 or i==5)
            y[x.INDEX['n4.GG.O1']]=int(i==7)
            drift=[int(y[x.INDEX[key]]!=y[x.INDEX[x.native(key)]]) for key in x.NATIVE]
            drift.extend([int(y[x.INDEX[key]]!=int(i in (0,1,4))) for key in x.REPEAT+x.REPLAY])
            rows.append(dict(slot=i%2,score=y,changes=dict(score=drift)))
        result=x.directions(rows,'score')
        self.assertEqual(result['by_row']['384.GG.O0'],dict(neither=3,split_only=1,direct_only=2,both=2))
        self.assertEqual(result['predicted']['384.GG.O'],dict(neither=5,split_only=1,direct_only=1,both=1))
        prev=x.old_control(rows,'score')
        self.assertEqual(prev['384.GG.O0'],dict(neither=3,earlier_only=1,current_only=2,both=2))
        rows[1]['changes']['score'][0]=1
        with self.assertRaises(AssertionError):x.directions(rows,'score')

    def test_direction_requires_contrast(self):
        yes=dict(sim_lo=.1,sim_hi=.3)
        no=dict(sim_lo=-.6,sim_hi=-.3)
        trial={r+'.'+key:{} for r in '37' for key in x.specifications('source')}
        trial.update({'3.D0':no,'3.DG':no,'3.DA':yes,'3.DA-D0':yes})
        a=x.decisions(trial,'source')['3']
        self.assertTrue(a['A'])
        self.assertFalse(a['opposite'])
        trial['3.DA-DG']=yes
        self.assertTrue(x.decisions(trial,'source')['3']['opposite'])
        assoc={r+'.'+key:{} for r in '37' for key in x.specifications('ordinary')}
        assoc.update({'7.AG-GG':yes,'7.AG-GA':yes})
        self.assertFalse(x.decisions(assoc,'ordinary')['7']['AG'])
        assoc['7.AG-AA']=yes
        self.assertTrue(x.decisions(assoc,'ordinary')['7']['AG'])
