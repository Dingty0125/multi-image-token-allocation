"""Recover all directions from the 3B likelihoods and independently score the receipt replication."""
from pathlib import Path
import argparse
import os
from hashlib import sha256
from .score import (plan,checked,read,item,digest,inventory,amount,store_grade,request,request_choice)
from .rates import record
from .rate_limits import flags
from analysis import rates,receipt_rates as results
from fraction_design import schedule,widths,planner

KEYS=('rktrain3','rktrain7')

def references(root,src='rktrain3'):
    spec=read(root/src/'spec.json')
    cases,_,index=inventory(root,'cord','eval')
    assert len(cases)==len(spec['checks'])==36
    assert spec['index']==index and spec['retriever']=='pceval3'
    for i,((uid,items),entry) in enumerate(zip(cases,spec['checks'],strict=True)):
        path=item(root,'pceval3',i)
        before=read(path)
        assert entry['anchor']==digest(path) and before['key']==uid
        after=entry['replay']
        for k in ('uids','value','weights'):assert after[k]==before[k]
        for a,b in zip(before['orders'],after['orders'],strict=True):
            assert a['flip']==b['flip'] and len(b['signals'])==2
            assert {k:x['ll'] for k,x in a['signals'].items()}=={k:x['ll'] for k,x in b['signals'].items()}
            for j,(u,v) in enumerate(zip(a['prompts'],b['prompts'],strict=True)):
                assert all(u[k]==v[k] for k in ('user','pack','neg','name'))
                prompt=request('cord',items,*divmod(j,2))
                assert sha256(prompt.encode()).hexdigest()==v['prompt_sha']
                assert request_choice(prompt,a['signals'])==request_choice(prompt,b['signals'])

def generate(root,key):
    if key not in KEYS:raise KeyError(key)
    for task in plan([key]):checked(task,root)
    references(root)
    spec=read(root/key/'spec.json')
    pairs,stats,index=inventory(root,'cord','train')
    assert spec['stats']==stats==dict(selected=186,distinct=184)
    assert spec['index']==index
    ids={uid:j for j,uid in enumerate(sorted(t[0] for t in pairs))}
    used={z['uid'] for _,items in pairs for z in items}
    assert len(used)==372 and len(ids)==len(pairs)==186
    for tag in ('dev','eval'):
        assert used.isdisjoint(z['uid'] for _,rows in inventory(root,'cord',tag)[0] for z in rows)
    settings=[schedule(384,k) for k in widths(384)]
    assert spec['settings']==settings
    rows=[]
    for i,(uid,labels) in enumerate(pairs):
        data=read(item(root,key,i))
        det_path=item(root,'rktrain3',i)
        det=read(det_path)
        assert uid==data['key']==det['key']
        assert data['uids']==det['uids']==[z['uid'] for z in labels]
        assert data['detector']==(None if key=='rktrain3' else digest(det_path))
        equal=len({amount(z['totals'][0]) for z in labels})==1
        for f,(g,q) in enumerate(zip(data['galleries'],det['orders'],strict=True)):
            assert q['flip']==f and len(q['signals'])==2
            assert g['visual']==data['value'][::1-2*f]
            for level,p in zip(g['levels'],planner(data['weights'][::1-2*f]),strict=True):
                assert all(level[k]==p[k] for k in ('ids','k','level'))
            for j,ans in enumerate(zip(*(u['answers'] for u in g['levels']),strict=True)):
                a,b=divmod(j,2)
                text=request('cord',labels,a,b)
                assert all(r['key']==j and r['prompt_sha']==sha256(text.encode()).hexdigest() for r in ans)
                d=request_choice(text,q['signals'])
                val=record('cord',settings,ans,d,a^b^f,labels[a^b])
                errors=[]
                for t in rates.RATES:
                    h=int(t[1])-1
                    tab=settings[h]['lookup']['native' if t[0]=='n' else 'fixed']
                    for arm in rates.ARMS:
                        ix=tab[0 if arm=='B' else int(arm[1])][arm[0]]
                        errors.append(int(amount(ans[h]['outputs'][ix]['pred']) is None))
                rows.append(dict(group=ids[uid],display=f,prompt=j,same_total=equal,fail=errors,
                                 **val,**flags(settings,ans)))
    rows.sort(key=lambda r:r['group'])
    assert len(rows)==spec['questions']==1488
    return dict(name=key,partition='train',dataset='cord',groups=186,
                rates=list(rates.RATES),columns=list(rates.ARMS),examples=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    opts=p.parse_args()
    os.umask(0o077)
    for key in opts.keys:
        out=generate(opts.work,key)
        dest=opts.work/'graded'/'receipts'/(key+'.json.gz')
        store_grade(out,dest)
        assert results.read(dest)==out
        if opts.require_identical:
            assert out==results.read(results.DATA/dest.name)
        print(key,results.family(out)['reversal'])

if __name__=='__main__':main()
