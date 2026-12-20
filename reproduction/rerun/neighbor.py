"""Construct anonymous answer traces for the sealed one-gallery example."""
from collections import Counter
from pathlib import Path
import argparse
import os
import math

from .score import (checked,plan,read,score,digest,store_grade,inventory,check_modules)
from analysis import neighbor as a
from neighbor_design import KSET,mask,rank_lists,signature


def trace(y,c):
    n=y['generated']
    assert n==len(y['tokens'])==len(y['gaps']) and 1<=n<=24
    assert y['margin']==y['gaps'][0] and all(math.isfinite(t) and t>=0 for t in y['gaps'])
    assert all(type(v)==int and v>=0 for v in y['tokens'])
    assert not y['capped'] or n==24
    c['generations']+=1


def verify_batch(z,ids,recipe,hook):
    check=z['check']
    assert check['verified']==72 and check['layers']==36 and check['cut']==18+len(ids[0])
    assert check['hooks']==(check['steps']*36 if hook else 0)
    assert check['steps']==max(x['generated'] for x in z['answers'])
    counts=[]
    for i,m,n in recipe:
        p=sum(q<384 for q in ids[i]);r=len(ids[i])-p
        assert m+n==len(ids[i]) and (p or m==0) and (r or n==0)
        counts.append([p,r])
    assert check['active']==counts and len(counts)==len(z['answers'])


def pack(work,key='wtretest3'):
    for task in plan([key]):
        checked(task,work)
    root=work/key
    cfg=read(root/'spec.json')
    assert cfg['batch']==8 and cfg['offset']==118 and cfg['target']==1 and cfg['answer_informed']
    g=rank_lists({m:read(work/('pheval'+m[0])/'0118.json')['weights'] for m in ['3b','7b']})
    disc=work/cfg['search']/'discovery.json'
    assert cfg['seal']==digest(disc) and cfg['parent']==digest(disc.parent/'spec.json')
    approved=read(disc)
    if key=='wtretest3':
        assert cfg['permutations']==approved['hybrids']
        side=approved['choice']['side']
    elif key=='wtjoint3':
        from neighbor_joint import compose
        frames=[read(disc.parent/f'{i:04d}.json') for i in range(72)]
        assert approved['digests']==[digest(disc.parent/f'{i:04d}.json') for i in range(72)]
        proposal=read(root/'joint.json')
        assert cfg['joint']==digest(root/'joint.json') and proposal==compose(frames,g)
        assert cfg['permutations']==proposal['choice']['permutations']
        side=proposal['choice']['sides']
        assert side==cfg['sides']
    else:
        raise ValueError(key)
    ranks=cfg['permutations']
    a.geometry(ranks,side)
    uid,items=inventory(work,'photo','eval')[0][118]
    assert cfg['key']==uid
    assert items[1]['label'].strip().lower()=='no'
    lookup={}
    c=Counter()
    def encode(y):
        trace(y,c)
        tok=tuple(y['tokens'])
        identity=lookup.setdefault(tok,(len(lookup),signature(y)))
        assert identity[1]==signature(y)
        v=score('photo',y['pred'],items[1])
        x=[identity[0],v['correct'],v['strict'],int(y['capped']),y['margin'],min(y['gaps']),y['generated']]
        a.validate(x)
        return x
    result=dict(outcome_informed=True,target=1,ranks=ranks,side=side,orders=[])
    for f in (0,1):
        checks=read(root/f'checks{f}.json')
        old=read(work/'yheval3'/'0118.json')['orders'][f]['hints'][1-f]
        assert checks['evidence']['prompt']==old['all_input_ids']
        assert checks['evidence']['pack']==old['pack'] and checks['display']==f
        c['seconds']+=checks['seconds']
        out={}
        for j,name in enumerate(a.POLS):
            part=read(root/f'{4*f+j:04d}.json')
            c['seconds']+=part['seconds']
            assert part['display']==f and part['sort']==name and part['evidence']==checks['evidence']
            readings=part['sweep']
            assert sum((v['ks'] for v in readings),[])==list(range(289))
            cells={t:[] for t in a.BACKENDS}
            for block in readings:
                ks=block['ks']
                ids=[mask(ranks[name],k,f) for k in ks]
                rows=[[i,288-k,k] if not f else [i,k,288-k] for i,k in enumerate(ks)]
                verify_batch(block['states'],ids,rows,False)
                assert block['baseline']['check']['visual']==288
                for t,m in [('split','states'),('plain','baseline')]:
                    assert len(ks)==len(block[m]['answers'])
                    cells[t].extend(encode(y) for y in block[m]['answers'])
            full=part['full']
            verify_batch(full['states'],[list(range(768))],[[0,384,384]],True)
            assert full['baseline']['check']['visual']==768
            dense={t:encode(full[m]['answers'][0]) for t,m in [('split','states'),('plain','baseline')]}
            out[name]=dict(curves=cells,dense=dense,trials={})
        hashes={}
        history={}
        for shape in (*a.SHAPES,'historical'):
            orders=checks['measurements'][shape]
            policies=('3b','7b') if shape=='historical' else a.POLS
            perm=g if shape=='historical' else ranks
            actual=[s for h in orders for s in h['cases']]
            want=[[p,k] for p in policies for k in KSET]
            assert actual==(want[::-1] if shape=='reverse' else want)
            single=shape in ('single','historical')
            assert len(orders)==(len(want) if single else 1)
            states={}
            plain={}
            for batch in orders:
                cases=batch['cases'];choices=[mask(perm[p],k,f) for p,k in cases]
                assert len(cases)==len(batch['baseline']['answers'])
                assert batch['baseline']['check']['visual']==288
                for (p,k),ids,h,y in zip(cases,choices,batch['packed'],batch['baseline']['answers'],strict=True):
                    if tuple(ids) in hashes:assert hashes[tuple(ids)]==h
                    hashes[tuple(ids)]=h
                    plain[p,k]=encode(y)
                expected=[[p,k,q] for p,k in cases for q in ([1,0] if shape=='reverse' else [0,1])]
                assert expected==batch['tags']
                for j,((p,k,q),row) in enumerate(zip(expected,batch['schedule'],strict=True)):
                    m=(144 if k==252 else 252) if q else k
                    assert row==[j//2,*([288-m,m] if f==0 else [m,288-m])]
                answers=[]
                assert len(batch['readings'])==(2 if single else 1)
                for i,block in enumerate(batch['readings']):
                    recipe=batch['schedule'][i:i+1] if single else batch['schedule']
                    verify_batch(block,choices,recipe,True)
                    answers.extend(block['answers'])
                for t,y in zip(expected,answers,strict=True):
                    states[tuple(t)]=encode(y)
            for name in policies:
                x=dict(split=[states[name,k,q] for k in KSET for q in (0,1)],plain=[plain[name,k] for k in KSET])
                if shape=='historical':
                    history[name]=x
                else:
                    out[name]['trials'][shape]=x
        result['orders'].append(dict(replay=out,historical=history))
    assert c['generations']==2*(4*290*2+4*3*6+2*6)
    a.report(result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--key',choices=['wtretest3','wtjoint3'],default='wtretest3')
    args=p.parse_args()
    os.umask(0o077)
    check_modules()
    result=pack(args.work,args.key)
    path=args.work/'graded'/('joint.json.gz' if args.key=='wtjoint3' else 'neighbor.json.gz')
    store_grade(result,path)
    assert result==a.load(path)
    print(path)
