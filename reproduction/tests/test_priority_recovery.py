import unittest
from itertools import product
import numpy as np
from analysis import priority_recovery as p


class Priority(unittest.TestCase):
    def test_binary_adverse(self):
        grid=list(product((0,1,2),repeat=4))
        values=np.array(grid).T[None,None,:,:]
        free=(values==2).astype(int)
        recorded=values%2
        lo=p.extreme(recorded,free,False).ravel()
        hi=p.extreme(recorded,free,True).ravel()
        for i,q in enumerate(grid):
            opts=[(0,1) if x==2 else (x,) for x in q]
            observed=[(1-b)*o*(m-c) for b,m,c,o in product(*opts)]
            self.assertEqual((min(observed),max(observed)),(lo[i],hi[i]))

    def test_full(self):
        for metric in ('score','exact'):
            a=p.family(metric,1000)
            z=p.secondary(metric,1000)
            self.assertEqual(len(a['terms']),100)
            self.assertEqual(len(z['terms']),64)
            for k,term in z['terms'].items():
                m,t,r,part=k.split('.')
                if r=='swap':
                    if part=='net':
                        left=a['terms'][m+'.predicted.'+t]
                        right=a['terms'][m+'.other.'+t]
                        self.assertAlmostEqual(term['estimate'],left['estimate']-right['estimate'])
                        self.assertTrue(term['adverse_low']<=term['estimate']<=term['adverse_high'])
                    continue
                levels=a['points'][m][r]['levels']
                table=a['points'][m][r]['changes'][t]
                if part=='ratio':
                    val=levels['n4']['r']-levels['f1' if t=='fixed' else 'n1']['r']
                else:
                    val=table['shared' if part=='shared' else 'others']/1488
                self.assertAlmostEqual(val,term['estimate'])
            for r in a['terms'].values():
                self.assertTrue(r['adverse_low']<=r['estimate']<=r['adverse_high'])

    def test_record_alignment(self):
        for model in '37':
            x,free,s=p.actions(model,'score')
            self.assertEqual(x.shape,(4,3,4,1488))
            self.assertEqual(x.shape,free.shape)
            self.assertEqual(sum(q[-1]!=q[-2] for q in s),16)
            for r in p.ROUTES:
                for t in p.TIMES:
                    for name in 'BMCO':
                        sid=1
                        key=p.mixed.index(t,r,name,sid)
                        self.assertEqual(p.mixed.COLS[key],
                          t+'.'+r[::-1]+'.'+name+('1' if name!='B' else ''))


if __name__=='__main__':unittest.main()
