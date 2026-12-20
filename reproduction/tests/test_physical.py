"""Small physical-page tests. No source documents, model or network required."""
from base64 import b64encode
import itertools,struct
from fractions import Fraction as F
import unittest
try:
    import numpy as np
except ImportError:np=None
if np is not None:
    from analysis import document_reuse as a
    from rerun import document_scores as raw


def row(slots,labels,m=3):
    s=[[float(-1-abs(i-j)) for i in range(m)] for j in slots]
    return dict(scores=s,targets=labels,length=[6]*len(slots),pixel=list(range(m)),
                unit=0,text=list(range(len(slots))),file=0,content=0)


@unittest.skipIf(np is None,'NumPy required for resampling')
class Physical(unittest.TestCase):
    def test_offsets(self):
        x=row([0,2,2],[[0],[1],[3]])
        self.assertTrue(a.invalid(x,1))
        self.assertTrue(a.invalid(x,0))
        z=a.outcomes(x,1)
        self.assertEqual([q['coverage'] for q in z],[0,1,1])
        self.assertEqual([q['Z'] for q in z],[0,F(1,3),F(1,3)])
        self.assertEqual([q['C'] for q in z],[0,0,1])
        self.assertEqual([q['O'] for q in z],[0,F(1,2),F(1,2)])
        self.assertEqual([q['plurality'] for q in z],[0,1,0])
        v=a.outcomes(x,0)
        self.assertEqual([q['coverage'] for q in v],[1,1,0])

    def test_recipient_direct(self):
        lab=[[0,2],[0,0],[1],[0,1,2],[8]]
        n=len(lab)
        for indices in itertools.product(range(3),repeat=3):
            chosen=[0,2,*indices]
            x=row(chosen,lab)
            v=a.outcomes(x,0)
            def pay(j,t):
                return F(lab[j].count(t),len(lab[j]))
            for i in range(n):
                self.assertEqual(v[i]['C'],pay(i,chosen[i]))
                self.assertEqual(v[i]['O'],sum(pay(i,chosen[j]) for j in range(n) if i!=j)/(n-1))
                self.assertEqual(v[i]['agree'],F(chosen.count(chosen[i])-1,n-1))
            a0=sum(pay(i,p)*pay(j,p) for i in range(n) for j in range(n) for p in range(3) if i!=j)
            self.assertEqual(sum(y['valid_agreement'] for y in v),a0/(n-1))

    def test_condition_once(self):
        z=row([0,0],[[0],[0]])
        y=dict(z,unit=1,targets=[[1],[1]])
        obj=dict(denominators=[6,2])
        p,_=a.aggregate(obj,'long',[z,y],0,False)
        self.assertEqual(p['exact']['C'],'1/4')
        p,_=a.aggregate(obj,'long',[z,y],0,True)
        self.assertEqual(p['exact']['C'],'1/2')

    def test_duplicates(self):
        z=row([0,0],[[1],[1]])
        y=dict(z,file=1,unit=1,text=[2,3])
        x=dict(z,file=2,unit=2,text=[4,5],pixel=[2,4,5],content=2)
        self.assertEqual(a.units(dict(external=[z,y,x]),'external',False),(2,[0,0,1]))
        self.assertEqual(a.units(dict(external=[z,y,x]),'external',True),(1,[0,0,0]))
        self.assertEqual([len(t['scores']) for t in a.combine([z,y,x])],[4,2])
        with self.assertRaises(AssertionError):a.combine([z,dict(y,pixel=[0,1,3])])

    def test_joint_bootstrap(self):
        data=np.array([[1.,0.,2.],[2.,3.,4.],[4.,2.,6.]])
        values=a.sample(np.random.default_rng(6),data,123)
        for r,s in zip(np.random.default_rng(6).integers(3,size=(123,3)),values,strict=True):
            total=sum(data[i] for i in r)
            np.testing.assert_array_equal(s,total[:2]/total[2])
        bad=a.simultaneous(np.ones(4),np.ones((30,4))*.1)
        self.assertFalse(bad['valid'] or bad['supported'])
        rng=np.random.default_rng(0)
        draws=rng.standard_normal((1000,4))*.01+.1
        ans=a.simultaneous(np.full(4,.1),draws)
        self.assertTrue(ans['valid'] and ans['supported'])
        exceed=max(abs(draws[0]-.1)/draws.std(axis=0,ddof=1))
        self.assertGreater(exceed,0)
        self.assertEqual(sum(max(abs(d-.1)/draws.std(axis=0,ddof=1))<=ans['critical'] for d in draws),950)

    def test_token_means(self):
        from collections import Counter
        h='f'*64
        ref=dict(encoded=h,key=h,length=2)
        rec=dict(rank=[0,1],prefix=39,scores=[-1.5,-1.5],aligned=True,steps=2,extra_text=82,visual=384)
        log=b64encode(struct.pack('<4f',-1,-2,-2,-1)).decode()
        z=dict(original=rec,visible=dict(question_sha=h,raw=h,encoded=h,words=2),checks={},f32=log,seconds=.2)
        cnt=Counter()
        self.assertEqual(raw.likelihood(z,2,ref,False,cnt)['scores'],rec['scores'])
        self.assertEqual(cnt['ties'],1)
        for k,v in [('rank',[1,0]),('scores',[-1.,-1.5]),('visual',192)]:
            with self.assertRaises(AssertionError):raw.likelihood(dict(z,original=dict(rec,**{k:v})),2,ref,False,cnt)
        with self.assertRaises(AssertionError):raw.unpack(log,5)
        with self.assertRaises(AssertionError):raw.unpack(b64encode(struct.pack('<f',float('nan'))),1)
