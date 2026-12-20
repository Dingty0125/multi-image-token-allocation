"""Gold-free prompting, common mask upper bounds, paired units and RI allocation."""
from itertools import product
from unittest import TestCase,skipIf
try:
    import numpy as np
except ModuleNotFoundError:np=None
if np is not None:
    from analysis import ri as x
    from analysis import shared as limit
    from rerun import ri as checker
    from ri_design import (priority,independent,transform,canonical,same_bag,design,ranks,REPEATED,
                           WIDTHS,R_KEYS,menu)
    from mixed_design import design as mixed
    from geometric_design import positions
    from polar_design3 import request


@skipIf(np is None,'NumPy needed for paired panels')
class Ceiling(TestCase):
    def test_exhaustive_binary_tables(self):
        for n in (4,9):
            count=0
            for start in range(0,1<<(2*n),4096):
                bits=np.arange(start,min(start+4096,1<<(2*n)))
                table=((bits[:,None]>>np.arange(n*2))&1).reshape(-1,2,n)
                a,b=limit.envelope(np.repeat(table[...,None],3,axis=-1))
                i,j=bits%2**n,bits//2**n
                self.assertTrue(np.array_equal((i>0).astype(int)+(j>0),a[:,0]))
                self.assertTrue(np.array_equal((bits>0).astype(int)+((i&j)>0),b[:,0]))
                count+=int((a[:,0]-b[:,0]).sum())
            self.assertEqual(count,3**n-2*2**n+1)

    def test_physical_not_oriented(self):
        q=np.zeros((4,9,3),dtype=int)
        for row,a in enumerate(('SG','GS','GS','SG')):q[row,x.BAL.index(a)]=1
        s=np.array([0,1,1,0])
        c,m=limit.shared(q,s)
        self.assertEqual(m['SGR']['shared'],2)
        self.assertEqual(m['SG']['free'],4)
        self.assertEqual(m['SG']['conflict_pairs'],2)
        self.assertTrue((c['SG-shared.SGR']==1).all())
        self.assertTrue((c['SG-GS']==2).all())
        c,m=limit.shared(q,1-s)
        self.assertEqual(m['SGR']['shared'],2)
        self.assertTrue((c['SG-shared.SG']==-1).all())
        self.assertTrue((c['SG-GS']==-2).all())
        with self.assertRaises(AssertionError):limit.shared(q,np.array([1,1,0,1]))

    def test_larger_menu(self):
        table=np.zeros((2,9,3),dtype=int)
        table[0,x.BAL.index('SR')]=1
        table[1,x.BAL.index('RS')]=1
        table[:,x.BAL.index('GG')]=1
        c,m=limit.shared(table,np.array([0,1]))
        self.assertEqual(m['SR']['conflict_pairs'],1)
        self.assertEqual(m['SGR']['conflict_pairs'],0)
        self.assertEqual(c['SR-shared.SGR'][0,0],0)
        self.assertEqual(c['SR-shared.SR'][0,0],1)

    def test_exception_budget(self):
        g=np.random.default_rng(4004)
        for n in range(1,8):
            table=g.integers(2,size=(n,2,4,1))
            F,U=limit.envelope(np.repeat(table,3,axis=3))
            for b in range(n+1):
                best=max(sum((F if flip else U)[i,0] for i,flip in enumerate(pattern))
                         for pattern in product((0,1),repeat=n) if sum(pattern)<=b)
                self.assertEqual(limit.optimum(int(U[:,0].sum()),int((F-U)[:,0].sum()),b),best)

    def test_adverse_grade_bounds(self):
        g=np.random.default_rng(53)
        arr=g.integers(2,size=(12,9,1))
        uncertain=np.array([[1,7],[1,6],[0,7],[4,2],[8,4]])
        val=np.repeat(arr,3,axis=2)
        for i,j in uncertain:val[i,j,1:]=[0,1]
        d=np.arange(12)%2
        bounds,_=limit.shared(val,d)
        for state in product(range(2),repeat=len(uncertain)):
            candidate=val.copy()
            for (i,j),v in zip(uncertain,state,strict=True):candidate[i,j]=v
            c,_=limit.shared(candidate,d)
            for k,a in c.items():
                self.assertTrue((a[:,0]>=bounds[k][:,1]).all())
                self.assertTrue((a[:,0]<=bounds[k][:,2]).all())


@skipIf(np is None,'NumPy needed for paired panels')
class Comparator(TestCase):
    def test_questions_and_routes(self):
        rows=[dict(query='green pea'),dict(query='apple')]
        scores={v['query']:dict(ll=dict(scores=(-3.1,-1.4))) for v in rows}
        for cue in (0,1):
            for neg in (0,1):
                a=request('cord',rows,cue,neg)
                w=transform(a)
                self.assertEqual(canonical(w),a)
                self.assertEqual(checker.route(w,scores,'W'),1-neg)
                self.assertEqual(checker.route(a,scores,'A'),1-neg)
                with self.assertRaises(AssertionError):canonical(w.replace('without','with'))
                with self.assertRaises(AssertionError):canonical(w.replace(rows[cue]['query'],'x',1))
        self.assertEqual(same_bag([4,6,3,4],[4,4,3,6]),[1,3])
        with self.assertRaises(AssertionError):same_bag([1,2],[2,3])

    def test_order_and_masks(self):
        rng=np.random.default_rng(2602)
        q=rng.normal(size=(26,128)).astype('f')
        v=rng.normal(size=(768,128)).astype('f')
        s=rng.random((2,384)).tolist()
        m=mixed(s)
        a=priority(v,q)
        self.assertEqual(a,priority(v,rng.permutation(q)))
        self.assertEqual(a,priority(v,np.vstack([q,q[-3:]])))
        report=independent(v,q,a)
        self.assertLess(report['score'],.0002)
        self.assertEqual(report['member'],0)
        self.assertLess(checker.verify_scores(a),.0001)
        cfg=design(s,a['scores'])
        rec={'ri':a,'membership':[{t:format(sum(1<<j for j in ids),'0192x')
                                   for t,ids in u['images'].items()} for u in cfg]}
        self.assertEqual(checker.rebuild(rec,s,m,{'score_check':0}),[r['images'] for r in cfg])
        for t,k,prev in zip(cfg,WIDTHS,m,strict=True):
            self.assertEqual(tuple(t['images']),menu(k))
            self.assertEqual([menu(k).index(v) for v in R_KEYS],[8,11,12])
            for a,i in REPEATED.items():self.assertEqual(t['images'][a],prev['images'][i])
        rec['membership'][0]['Pool']='0'*192
        with self.assertRaises(AssertionError):checker.rebuild(rec,s,m,{'score_check':0})

    def test_exact_ties(self):
        z=priority(np.ones((768,4),'f'),np.ones((4,4),'f'))
        self.assertEqual(ranks(z['scores']),list(range(768)))
        self.assertEqual(z['counts'],[[384]+[0]*15]*2)
        for row in design([[1]*384]*2,z['scores']):
            a=row['images'];n=row['k']//2
            self.assertEqual(a['Pool'],list(range(row['k'])))
            self.assertEqual(a['RR'],list(range(n))+list(range(384,384+n)))
        with self.assertRaises(AssertionError):priority(np.zeros((768,4),'f'),np.ones((4,4),'f'))

    def test_direct_layout(self):
        self.assertEqual(len(x.COLS)-3,84)
        self.assertEqual(len(x.REPEAT),12)
        self.assertEqual(set(positions()),set(x.SPLIT))
        self.assertEqual(len(x.LINKS),51)
        rows=np.broadcast_to(np.arange(len(x.COLS))[None,:,None],(2,len(x.COLS),3))
        for k in WIDTHS:
            _,v=x.readouts(rows,np.array([0,1]),'A',k)
            for tag in x.BAL:
                self.assertEqual(v[tag][0,0],x.INDEX[f'A.{k}.'+tag])
                self.assertEqual(v[tag][1,0],x.INDEX[f'A.{k}.'+tag[::-1]])
            self.assertEqual(v['opposite'][0,0],x.INDEX[f'A.{k}.R1'])
            self.assertEqual(v['opposite'][1,0],x.INDEX[f'A.{k}.R0'])
            for t in ('RO','SO','R'):
                self.assertEqual(v[t][0,0],x.INDEX[f'A.{k}.{t}0'])
                self.assertEqual(v[t][1,0],x.INDEX[f'A.{k}.{t}1'])
        self.assertEqual(x.reverse_map('384.RO1'),'n4.O1')
        self.assertEqual(x.displayed('96.SO1'),'96.SS.O1')

    def test_group_matrices(self):
        g=np.random.default_rng(3447)
        keys=x.KEYS
        n=1488
        frames={k:{} for k in x.FAMILIES}
        for p,key in enumerate(keys):
            base=[dict(group=i//8,display=i//4%2,prompt=i%4,slot=i%2,annotated=i//4%2^(i//2%2)^(i%2),
                       same=i//8 in (126,178)) for i in range(n)]
            def fake(names):
                return [dict(v,**{k:g.integers(2,size=len(names)).tolist()
                                if k in ('score','exact') else [0]*len(names) for k in x.FIELDS}) for v in base]
            z=dict(name=key,examples=fake(x.COLS))
            h=dict(name=x.mx.KEYS[p],examples=fake(x.mx.COLS))
            data,info=x.tables(z,h,'score')
            report=x.descriptive(z,'score')
            self.assertEqual(len(report['per_request']),18)
            for contrast,counts in report['per_request'].items():
                self.assertEqual(sum(counts.values()),1488)
                section=data['word'][key[-1]+'.'+contrast]
                self.assertEqual(section[:,0].sum(),counts['win']-counts['loss'])
            for k,v in data.items():frames[k].update(v)
            for k in x.WIDTHS:
                for mode in x.DIRECTED:
                    row=info[str(k)][mode]
                    self.assertEqual(row['predicted']-row['shared'],row['vs_'+mode]['net'])
                    self.assertEqual(row['conflict_pairs']-row['vs_'+mode]['missed'],row['vs_'+mode]['net'])
        for k,(size,seed) in x.FAMILIES.items():
            self.assertEqual(len(frames[k]),size)
            self.assertTrue(all(a.shape==(186,3) for a in frames[k].values()))
            summary=x.assess(frames[k],k,False)
            self.assertEqual(summary['draws'],10000)
            self.assertEqual(summary['seed'],seed)
