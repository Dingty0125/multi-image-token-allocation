"""An independent exhaustive test via set unions and a resource allocation recurrence."""
from itertools import combinations,product
from unittest import TestCase,skipIf
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import display as d


def exact(actions):
    covered=[sum(1<<j for j in range(4) if a&(1<<j)) for a in actions]
    out=[0]*5
    for n in range(1,5):
        for active in combinations(covered,n):
            total=0
            for x in active:total|=x
            out[n]=max(out[n],total.bit_count())
    return out


@skipIf(np is None,'NumPy needed for displayed masks')
class Reuse(TestCase):
    def test_every_complete_four_by_four_table(self):
        lut=np.asarray(list(product(range(16),repeat=4)))
        matrix=((lut[:,None,:]>>np.arange(4)[None,:,None])&1)
        u=d.optimum(matrix[...,None])[:,:,0]
        independent=np.array([exact(x) for x in lut.tolist()])
        self.assertTrue(np.array_equal(independent,u))
        slots=np.array([[0,1,1,0]]*len(lut)).reshape(-1)
        z=np.repeat(matrix.reshape(-1,4)[:,:,None],3,axis=2)
        stats,terms=d.measures(z,slots)
        self.assertTrue(np.array_equal(terms['U2-U1'][:,0],u[:,2]-u[:,1]))
        by_cue=sum(max((v&3).bit_count() for v in row)+max((v&12).bit_count() for v in row)
                   for row in lut.tolist())
        self.assertEqual(stats['cue_common'],by_cue)
        self.assertEqual(stats['P']-by_cue,stats['predicted_minus_cue'])
        self.assertEqual(by_cue-int(u[:,1].sum()),stats['cue_minus_one'])
        self.assertEqual(stats['minimal'][0],1)
        self.assertEqual(stats['minimal'][4],24)
        self.assertEqual(stats['P'],4*(len(lut)//2))

    def test_complete_position_hash(self):
        from hashlib import sha256
        from rerun.display_check import coordinates
        previous=None
        for length in (805,819,849):
            z=np.repeat(np.arange(length,dtype='<i8')[None],3,axis=0)
            for start in (15,401):
                origin=z[0,start]
                z[:,start:start+384]=origin+np.array([np.zeros(384),np.repeat(np.arange(24),16),np.tile(np.arange(16),24)])
                z[:,start+384:]-=384-24
            pack=dict(start=15,full_len=length,end=z[0,-1],pos_sha=sha256(z.tobytes()).hexdigest())
            visual=coordinates(pack)
            if previous is not None:self.assertEqual(previous,visual)
            previous=visual
            for j in (14,15,398,399,401,784,length-1):
                t=z.copy()
                t[2,j]+=1
                with self.assertRaises(AssertionError):coordinates(dict(pack,pos_sha=sha256(t.tobytes()).hexdigest()))

    def test_multiple_displays_and_reversal(self):
        g=np.random.default_rng(460)
        for n in (1,2,3,10,29):
            m=g.integers(0,2,size=(4*n,4,1))
            slot=np.tile([1,0,1,0],n)
            x=np.repeat(m,3,axis=2)
            u=d.optimum(x.reshape(-1,4,4,3))[:,:,0]
            s,r=d.measures(x,slot)
            t,q=d.measures(x,1-slot)
            self.assertEqual(s['P'],t['Q'])
            self.assertTrue(np.all(r['P-U1']+q['P-U1']<=0))
            opt=[0]
            for row in u:
                nxt=[0]*(len(opt)+4)
                for i,v in enumerate(opt):
                    for j,w in enumerate(row):nxt[i+j]=max(nxt[i+j],v+w)
                opt=nxt
            self.assertEqual([d.budget(u,b) for b in range(4*n+1)],opt)

    def test_adverse(self):
        rng=np.random.default_rng(835)
        m=rng.integers(2,size=(12,4,1))
        slot=np.tile([0,1,0,1],3)
        raw=np.repeat(m,3,axis=2)
        marked=[(0,0),(2,1),(1,3),(4,1),(8,2)]
        for i,j in marked:raw[i,j,1:]=[0,1]
        _,bounds=d.measures(raw,slot)
        for r in product((0,1),repeat=len(marked)):
            x=raw.copy()
            for (i,j),v in zip(marked,r,strict=True):x[i,j]=v
            _,vals=d.measures(x,slot)
            for k,a in vals.items():
                self.assertTrue(np.all(a[:,0]>=bounds[k][:,1]))
                self.assertTrue(np.all(a[:,0]<=bounds[k][:,2]))

    def test_more_questions_can_break_concavity(self):
        sets=[{1,2,3},{1,4},{2,5},{3,6}]
        ans=[max(len(set().union(*a)) for a in combinations(sets,i)) for i in range(5)]
        self.assertEqual(ans,[0,3,4,6,6])
        with self.assertRaises(AssertionError):d.optimum(np.ones((1,6,4,1),int))

    def test_two_reader_family(self):
        rng=np.random.default_rng(250)
        records=[]
        for key in d.ri.KEYS:
            rows=[]
            for i in range(1488):
                rows.append(dict(group=i//8,display=i//4%2,prompt=i%4,slot=i%2,
                                 annotated=i//4%2^(i//2%2)^(i%2),same=False,
                                 score=rng.integers(2,size=87).tolist(),cap=[0]*87,tie=[0]*87))
            records.append(dict(name=key,examples=rows))
        z=d.evaluate(records,'score',False)
        self.assertEqual(len(z['scores']),32)
        self.assertEqual(len(z['totals']),8)
        self.assertEqual(len(z['above_common']),8)
        for k,v in z['totals'].items():
            self.assertEqual(v['P']-v['uniform'][1],z['scores'][k+'.P-U1']['net'])
