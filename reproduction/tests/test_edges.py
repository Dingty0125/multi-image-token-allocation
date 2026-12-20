import itertools
import unittest
from analysis import edges as e
from rerun.score import read
from edge_design import setting,planned,priorities,required

def packet(m,c,balanced=(0,0,0),skewed=(1,1,1)):
    def cells(v):
        return [[int(x),float(x),int(x),0,0.125] for x in v]
    arms=dict(B=cells(balanced),M=cells(m),C=cells(c),O=cells(skewed))
    import copy
    return dict(batch=arms,single=copy.deepcopy(arms),plain=copy.deepcopy({k:arms[k] for k in 'BO'}))


class TransitionTests(unittest.TestCase):
    def test_sum_of_modal_counts(self):
        z=packet([0,1,0],[1,0,0])
        x=e.stats(z,2,'stable')
        self.assertEqual((x['misses'],x['four'],x['base'],x['opposite'],x['single']),(4,1,1,1,1))
        z['batch']['M'][1][-1]=0
        u=e.stats(z,2,'stable')
        self.assertEqual(u['verified'],6/9)
        self.assertEqual(u['opposite'],0)
        self.assertGreater(x['errors_one'],0)
        self.assertEqual(u['errors_one'],0)
        z['plain']['B'][0][0]=1
        self.assertEqual(e.stats(z,2,'stable')['base'],0)

    def test_distinct_ordinary(self):
        z=packet([0,1,1],[0,0,0],(0,1,1))
        self.assertEqual(e.stats(z)['any'],0)

    def test_binary_checker(self):
        for bits in itertools.product((0,1),repeat=6):
            z=packet(bits[:3],bits[3:])
            s=e.stats(z,2,'stable')
            self.assertEqual(bool(s['base']),len(set(bits[:3]))+len(set(bits[3:]))>2)
            self.assertEqual(s['opposite'],s['four'])
            self.assertEqual(s['single'],s['base'])

    def test_real_joint_only(self):
        z=packet([0]*3,[0]*3)
        for arm,raw in [('M',[.8,.55,.7]),('C',[.4,.65,.5])]:
            for i,t in enumerate(raw):
                for f in ('batch','single'):
                    z[f][arm][i][1]=t
                    z[f][arm][i][0]=100+10*i+int(arm=='M')
        self.assertEqual(e.stats(z)['base'],1)
        self.assertEqual(e.stats(z)['single'],0)

    def test_all_cuts(self):
        for n in (384,768):
            weights=[[1.]*n,list(range(n))]
            arm=setting(n)
            ids=planned(weights)
            k=arm['k']
            self.assertEqual(len(arm['actions']),21)
            for d,mapping in enumerate(arm['lookup']):
                for first,second in e.PAIRS:
                    p=priorities(weights)
                    for bit,rank in ((first,k//2),(second,7*k//8)):
                        if bit:
                            side=d^(bit-1)
                            r=rank if side==d else k-rank
                            p[side][r-1:r+1]=p[side][r-1:r+1][::-1]
                    for name in e.ARMS:
                        edit=first if name in 'BM' else second
                        r,m0,m1=arm['actions'][mapping[name][edit]]
                        count=k//2 if name in 'BM' else 7*k//8
                        a0=count if d==0 else k-count
                        self.assertEqual(ids[r],sorted(p[0][:a0]+p[1][:k-a0]))
                        self.assertEqual([m0,m1][d],7*k//8 if name in 'MO' else k//2)

    def test_all_binary_partitions(self):
        partitions=[(0,0,0),(0,0,1),(0,1,0),(0,1,1),(0,1,2)]
        high=[0,0]
        for b,o in itertools.product(partitions,repeat=2):
            for v in itertools.product((0,1),repeat=6):
                z=packet(v[:3],v[3:])
                for u,a in (('B',b),('O',o)):
                    for j,p in enumerate(a):
                        for mode in ('batch','plain','single'):
                            z[mode][u][j][0]=5+p
                r=e.stats(z,2,'stable')
                self.assertEqual(r['opposite'],int(r['errors_one']>0))
                self.assertEqual(r['four'],r['opposite'])
                self.assertEqual(r['base'],r['single'])
                self.assertLessEqual(r['errors_one'],r['misses'])
                high=[max(high[0],r['misses']),max(high[1],r['errors_one'])]
        self.assertEqual(high,[5,3])

    def test_unrelated_tie(self):
        z=packet([0,1,0],[0,0,0])
        z['again']={u:[y[:] for y in table] for u,table in z['batch'].items()}
        z['again']['C'][2][4]=0
        self.assertEqual(e.stats(z,2,'stable')['base'],1)
        z['again']['B'][0][4]=0
        self.assertEqual(e.stats(z,2,'stable')['base'],0)

    def test_trigger(self):
        arm=setting(384)
        q=dict(pred='a',tokens=[7],generated=1,capped=False)
        rows=[dict(q) for _ in arm['actions']]
        self.assertEqual(required(rows,arm)['targets'],[])
        rows[arm['lookup'][1]['C'][2]]['tokens']=[2]
        self.assertEqual(required(rows,arm)['targets'],[1])
        rows[arm['lookup'][0]['M'][1]]['tokens']=[2]
        self.assertEqual(required(rows,arm)['targets'],[0,1])


if __name__=='__main__':
    unittest.main()
