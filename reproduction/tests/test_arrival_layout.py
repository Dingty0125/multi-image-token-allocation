"""Challenge coded prompt layouts and independent reconstruction without a checkpoint."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import product
import unittest

try:
    import numpy as np
    from rerun import arrival as raw, arrival_selector as sel, arrival_layout as layout
    from rerun.jobs import plan,registry
    from analysis import arrival_inputs as a
    import window_design as d
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    np=None


def hx(s):
    return sha256(str(s).encode()).hexdigest()


def vision(m,smol=False):
    visual=list(map(hx,range(m)))
    if smol:
        pre=[0,2,3,4,5]+([6]+[1]*81+[7])*5*m
        return dict(visual=visual,tiles=m*5,prefix=pre,token=1,suffix=[4,3,2])
    return dict(visual=visual,weights=[[1.]*768 for _ in visual],
                vision=[dict(order_sha=hx('ord'),mean=1.,merger=True,out_cosine=1.) for _ in visual])


def separate(m):
    """Use explicit position rows with two consecutive markers between pages."""
    time=0
    positions=[]
    visual=[]
    for i in range(m):
        for _ in range(15 if not i else 1):
            positions.append([time]*3)
            time+=1
        for r,c in product(range(32),range(24)):
            visual.append(len(positions))
            positions.append([time,time+r,time+c])
        time+=32
        positions.append([time]*3)
        time+=1
    return positions,visual,time


def packed(m,smol,meta,bank):
    prompt=12
    if smol:
        vi=[j for j,t in enumerate(meta['prefix']) if t==meta['token']]
        start=len(meta['prefix'])
        positions=[[j]*3 for j in range(start+prompt+len(meta['suffix']))]
    else:
        positions,vi,time=separate(m)
        start=len(positions)
        positions+=[[time+j]*3 for j in range(prompt+5)]
    table=dict(zip(vi,range(len(vi)),strict=True))
    fp=lambda y:hx_bytes(np.array(y,dtype='<i8').T.tobytes())
    shape={}
    for k,ids in bank.items():
        use=set(ids)
        pairs=[(i,u) for i,u in enumerate(positions) if i not in table or table[i] in use]
        selected=[u for i,u in pairs]
        prefix=[u for i,u in pairs if i<start]
        shape[k]=dict(seq=len(selected),cut=len(prefix),pos=fp(selected),prefix=fp(prefix))
    return dict(user_count=prompt,shapes=shape,answers={name:None for name in bank},
                pack=dict(full_len=len(positions),start=vi[0],end=positions[-1][0],pos_sha=fp(positions)))


def hx_bytes(blob):
    return sha256(blob).hexdigest()


def signal(scores,w=384,dev=False):
    z=dict(prefix=39,aligned=True,visual=w,steps=2,extra_text=41*len(scores),scores=scores,
           rank=sorted(range(len(scores)),key=lambda i:-scores[i]),logp=[[v,v] for v in scores])
    if dev:z.update(first_cos=1.)
    return z


@unittest.skipIf(np is None,'needs NumPy')
class Layout(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(set(raw.JOBS),{k for k,t in registry().items() if t.program=='window_run'})
        self.assertEqual(len(raw.JOBS),18)
        for key in raw.JOBS:
            required=plan([key])
            task=required[-1]
            panel=task.options[task.options.index('--treatment')+1]
            name,parents=d.ancestry(panel,'sm' in key,key[-1],key.startswith('ao'))
            self.assertEqual(name,key)
            self.assertLessEqual(set(parents),{r.key for r in required[:-1]})
            if 'eval' in key:self.assertLessEqual(set(raw.gate_keys(panel)),set(task.requires))
            self.assertEqual(task.blocks,1 if 'sm' in key else d.BLOCKS[panel])

    def test_widths_counts_ties(self):
        self.assertEqual(vision(2)['weights'][0][:2],[1.,1.])
        total=0
        for n,count in d.COUNT.items():
            table=layout.rebuild(vision(3),'triple',n,False,False)
            total+=n*count*len(table)
            self.assertEqual(set(table),a.actions('triple',n))
            for i in range(3):
                self.assertEqual(table['one'+str(i)],list(range(i*768,i*768+384)))
                self.assertEqual(Counter(x//768 for x in table['ratio'+str(i)]),
                                 {j:336 if i==j else 24 for j in range(3)})
            sizes=d.assignments(n)
            self.assertEqual(sum(len(table['b'+str(384+3*j)]) for j in sizes),384*(n+1))
        self.assertEqual(total,4264)
        self.assertEqual(len(d.ordered_actions('triple',1,True)),24)
        self.assertEqual(len(d.ordered_actions('window',4,False)),7)

    def test_coordinates(self):
        for m,smol in product((2,3),(False,True)):
            meta=vision(m,smol)
            panel='triple' if m==3 else 'window'
            bank=layout.rebuild(meta,panel,1,smol,True)
            q=packed(m,smol,meta,bank)
            cost=layout.positions(q,meta,m,smol,bank)
            self.assertEqual(cost,q['pack']['full_len']-len(bank['dense']))
            for field in ('cut','seq','prefix','pos'):
                bad=deepcopy(q)
                bad['shapes']['one0'][field]=None
                with self.assertRaises(AssertionError):layout.positions(bad,meta,m,smol,bank)
            q['pack']['pos_sha']='f'*64
            with self.assertRaises(AssertionError):layout.positions(q,meta,m,smol,bank)

    def test_selector_coordinates(self):
        for m,w in product((2,3),(384,192)):
            bank=d.selector(vision(m)['weights'])['large' if w==384 else 'small']
            pos,vi,start=separate(1)
            pos+=[[start+j]*3 for j in range(23)]
            paths=[[p for j,p in enumerate(pos) if j<15+w//m or j>vi[-1]] for _ in range(m)]
            ref=hx_bytes(np.asarray(paths,dtype='<i8').transpose(2,0,1).tobytes())
            self.assertEqual(sel.pos_digest(bank,39),ref)
            x=signal([-2.]*m,w,True)
            z=dict(scores=[-2.]*m,slot=0,delta=0.,max_token=0.,pos=ref,hidden=hx('prefix'),
                   length=41+w//m,prefix=39+w//m)
            sel.independent(x,z,bank,ref)
            for change in (dict(pos=hx('bad')),dict(slot=1),dict(delta=.002),dict(length=1)):
                with self.assertRaises(AssertionError):sel.independent(x,dict(z,**change),bank,ref)

    def test_log_probabilities(self):
        for scores,winner,tie in [([-1.,-1.],0,1),([-2.,-1.,-1.],1,1),([-3.,-2.,-1.],2,0)]:
            m=len(scores)
            v=signal(scores,dev=True)
            self.assertEqual(sel.likelihood(v,m,'large',2,True),(winner,tie))
            for change in [dict(logp=[[0.,0.]]*m),dict(first_cos=.999),dict(aligned=False),dict(steps=3),
                           dict(scores=[float('nan')]*m),dict(extra_text=1),dict(rank=v['rank'][::-1])]:
                with self.assertRaises(AssertionError):sel.likelihood(dict(v,**change),m,'large',2,True)

    def test_equivalent_questions(self):
        def row(text,raw):
            return dict(question_sha=hx(text),raw=hx(raw),encoded=hx(raw+'tok'),words=2,large=signal([-1.,-3.]))
        out=dict(target=[row(' a','a'),row('a','a')],external=[row('a','a')])
        identities={}
        duplicates=Counter()
        sel.shared_text(out,identities,duplicates)
        self.assertEqual(duplicates['target.raw'],1)
        self.assertEqual(duplicates['donor.encoded.0'],2)
        self.assertEqual(duplicates['donor.question_sha.0'],1)
        self.assertEqual(duplicates['target.question_sha'],0)
        out['external'][0]['large']=signal([-3.,-1.])
        with self.assertRaises(AssertionError):sel.shared_text(out,{},Counter())

    def test_reverse_and_alias(self):
        a0=dict(metadata=vision(2),aliases=[0,0,1],target=[dict(question_sha=hx(k),raw=hx(k),
                  encoded=hx(k),words=2,large=signal([-1.,-3.]),small=signal([-1.,-1.],192)) for k in ('x','y')])
        a1=deepcopy(a0)
        for v in a1['metadata'].values():v.reverse()
        for q in a1['target']:q['large']=signal([-3.,-1.])
        sel.swapped(a0,a1)
        a1['target'][1]['large']=signal([-1.,-3.])
        with self.assertRaises(AssertionError):sel.swapped(a0,a1)
        g=dict(items=[dict(qsha=hx(k),qlen=1) for k in ('x','x','y')])
        self.assertEqual(list(map(len,sel.requests(g,a0))),[2,1])
        with self.assertRaises(AssertionError):sel.requests(g,dict(aliases=[0,1,2]))


if __name__=='__main__':unittest.main()
