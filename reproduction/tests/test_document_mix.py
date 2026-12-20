"""Physical assignment and component-weighted comparisons on synthetic cases only."""
from itertools import permutations,product
from hashlib import sha256
from unittest import TestCase,skipIf
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import document_mix as x
    from rerun import document_mix as raw


@skipIf(np is None,'NumPy needed for page assignment')
class DocumentMix(TestCase):
    def test_physical(self):
        for weights in ([list(range(768)),[1]*768],[[1]*768,list(range(767,-1,-1))]):
            plans=[raw.design(weights,j) for j in (0,1)]
            self.assertTrue(raw.verify_masks(plans,weights))
            for j,table in enumerate(plans):
                for k in x.WIDTHS:
                    for t in x.TAGS:
                        mask=table[f'{k}.{t}']
                        left=sum(i<768 for i in mask)
                        self.assertEqual(len(mask),k+192*int(t=='Paid'))
                        self.assertEqual(left,(k//8 if j else 7*k//8) if t=='O' else len(mask)//2)
                        if t not in ('O','Paid'):
                            a=[i for i in mask if i<768]
                            b=[i for i in mask if i>=768]
                            self.assertEqual(a,table[f'{k}.'+t[0]*2][:k//2])
                            self.assertEqual(b,table[f'{k}.'+t[1]*2][k//2:])
            plans[0]['768.Paid'][0]=100000
            with self.assertRaises(AssertionError):raw.verify_masks(plans,weights)

    def test_physical_and_assigned(self):
        for slot in (0,1):
            spec=x.designs(slot)
            self.assertEqual(tuple(spec),x.FAMILY)
            for k in x.WIDTHS:
                a=x.NAMES.index(f'{k}.SG')
                b=x.NAMES.index(f'{k}.GS')
                self.assertEqual(x.locate(k,'SG',slot),(a,b)[slot])
                self.assertEqual(x.locate(k,'GS',slot),(b,a)[slot])
                self.assertEqual(x.locate(k,'page1',slot),a)
                self.assertEqual(x.locate(k,'page2',slot),b)

    def test_hash(self):
        pos=np.repeat(np.arange(1593,dtype='<i8')[None,:],3,axis=0)
        for start in (15,785):
            origin=pos[0,start]
            pos[:,start:start+768]=origin+np.stack([np.zeros(768),np.arange(768)//24,np.arange(768)%24])
            pos[:,start+768:]-=768-32
        pack=dict(full_len=pos.shape[1],start=15,end=pos[0,-1],pos_sha=sha256(pos.tobytes()).hexdigest())
        for ids in ([0,1,768,1535],list(range(0,1536,2)),list(range(16,42))):
            ok=np.ones(pos.shape[1],dtype=bool)
            ok[15:783]=0
            ok[785:1553]=0
            ok[[i+15 if i<768 else i+17 for i in ids]]=1
            self.assertEqual(raw.position_hash(pack,ids),sha256(pos[:,ok].tobytes()).hexdigest())
        with self.assertRaises(AssertionError):raw.position_hash(dict(pack,end=-1),[3])

    def test_adverse(self):
        rng=np.random.default_rng(93)
        r=dict(score=rng.uniform(size=12),same_trace=list(range(12)),tie=[1]*12,cap=[0]*12)
        for slot in (0,1):
            for key,terms in x.designs(slot).items():
                obs,low,high=x.contribution(r,'score',terms)
                self.assertAlmostEqual(obs,sum(v*r['score'][i] for i,v in terms))
                ids=list({i for i,v in terms})
                values=[]
                for c in product((0,1),repeat=len(ids)):
                    mapping=dict(zip(ids,c,strict=True))
                    values.append(sum(v*mapping[i] for i,v in terms))
                self.assertEqual([low,high],[min(values),max(values)])
        r['same_trace'][3]=2
        self.assertEqual(x.contribution(r,'score',[(2,1),(3,-1)]),(0.,0.,0.))

    def test_shuffle(self):
        rng=np.random.default_rng(731)
        rows=[]
        expected=[]
        counts=[]
        for g,sizes in enumerate(([3,2],[4],[2,1])):
            total=0.
            for n in sizes:
                hs=[int(j%2==0) for j in range(n)]
                a=rng.uniform(size=(n,12))
                for j,v in enumerate(hs):rows.append(dict(group=g,gallery=len(counts),slot=1-v,score=a[j]))
                scores=lambda w:sum(row[2 if p else 3] for p,row in zip(w,a,strict=True))
                total+=scores(hs)-np.mean([scores(z) for z in permutations(hs)])
                counts.append(n)
            expected.append(total/sum(sizes))
        cross=x.gallery_check(rows,768,'score')
        self.assertAlmostEqual(cross['change'],np.mean(expected))
        self.assertEqual(cross['active'],4)
        self.assertEqual(cross['galleries'],5)

    def test_shared_draws_and_repeated_inputs(self):
        rng=np.random.default_rng(314)
        group=np.repeat(np.arange(173),[5]*142+[4]*31)
        self.assertEqual(len(group),834)
        obj=dict(records=834,groups=173,signatures=831,duplicates=[dict(rows=[i,i+1]) for i in (0,5,10)])
        rows=[dict(group=int(g),gallery=int(g),target=j%2,slot=int(j%3==0),
                   score=rng.uniform(size=12).tolist(),tie=[0]*12,cap=[0]*12,same_trace=list(range(12)))
              for j,g in enumerate(group)]
        x1=x.assess(rows,obj,'score')
        self.assertEqual(len(x1['scores']),15)
        self.assertEqual(len(x1['duplicate_checks']),11)
        for label,v in x1['scores'].items():
            self.assertAlmostEqual(v['est'],v['adverse'])
            self.assertAlmostEqual(v['est'],v['hit']+v['miss'])
        d=x1['scores']
        self.assertAlmostEqual(d['change.SG-GS']['est'],d['768.SG-GS']['est']-d['192.SG-GS']['est'])
        self.assertEqual(x1['draws'],10000)
