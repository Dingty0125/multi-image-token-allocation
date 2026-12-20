"""Validate all shared-prefix completions, all raw answers, detector slots and the mixed GG replay."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import argparse,os,json,math
from functools import lru_cache
from analysis import suffix as app,plateau
from .encoding import validate_level,geo,metric,compare
from .score import read,digest,item,inventory,request,request_choice,plan,checked,store_grade,amount
from .mixed import diagnostics,verify_masks
from .display_check import coordinates
from fraction_design import schedule
from suffix_design import design,parent_matches


@lru_cache(None)
def orders():
    full,u,prev=plateau.history(24,16)
    assert u==123 and prev=={'radius2':2,'sites':[376]}
    fixed=full[:u]
    tail=full[u:]
    assert tail==tuple(sorted(tail))
    def priority(i):return (sha256(b'261270|'+str(i).encode()).digest(),i)
    j=fixed+tuple(sorted(tail,key=priority))
    assert plateau.history(24,16,j)[1:]==(u,prev)
    return fixed,tail,full,j


def geometry(cfg,weights,prior):
    verify_masks(prior,weights)
    assert len(cfg)==1 and cfg[0]==design(weights)
    v=cfg[0]
    assert v['schedule']==schedule(384,384) and v['lookup']=={'G':[0,9,10],'A':[4,11,12]}
    assert parent_matches(v,prior)
    fixed,remaining,g,j=orders()
    sides=[]
    for w in weights:
        assert len(w)==384 and all(math.isfinite(z) and z>=0 for z in w)
        s=tuple(sorted(range(384),key=lambda i:(-w[i],i)))
        a=fixed+tuple(sorted(remaining,key=lambda i:(-w[i],i)))
        assert all(sorted(x)==list(range(384)) and x[:123]==fixed for x in (g,j,a))
        for k in (192,336):
            assert max(w[i] for i in a[k:])<=min(w[i] for i in a[123:k])
        sides.append(dict(G=g,A=a,J=j,S=s))
    expected=[]
    for k in app.LABELS:
        a,b=k if len(k)==2 else (k[0],)*2
        n=192 if len(k)==2 else (336 if k[-1]=='0' else 48)
        left=sorted(sides[0][a][:n])
        right=sorted(sides[1][b][:384-n])
        desired=left+[384+i for i in right]
        assert len(desired)==384 and desired==sorted(set(desired))
        expected.append(desired)
    assert v['images']==expected and len(set(map(tuple,expected)))==14
    return v


def compare_both(stats,name,split,direct,top,sim,loc,grade):
    compare(stats,name,split,direct,top,sim,loc,grade)
    left,right=grade(split['pred']),grade(direct['pred'])
    for index,key in ((1,'grade'),(2,'exact')):
        v=stats[name]
        v[key+'_split_only']+=int(left[index]>right[index])
        v[key+'_direct_only']+=int(left[index]<right[index])
        assert v[key]==v[key+'_split_only']+v[key+'_direct_only']


def extract(s,cur,prior,cfg,loc,target,stats):
    q,=cur['levels']
    assert cfg['k']==q['k']==384
    main=q['direct']
    geo.direct(main,14,cur['pack']['full_len']-384,s['eos'])
    records=main['answers']
    got=dict(zip(app.DIRECT,records,strict=True))
    assert set(q['results'])==set(app.BANKS)
    table=cfg['schedule']['lookup']['fixed']
    assert table==cfg['schedule']['lookup']['native']
    for tag in app.BANKS:
        step=q['results'][tag]
        validate_level(step,cfg,s,cur['pack']['full_len'])
        for arm in app.ARMS:
            side=0 if arm=='B' else int(arm[1])
            got['n4.'+tag+tag+'.'+arm]=step['outputs'][table[side][arm[0]]]
        if not s['smoke']:
            assert not step['combined']
            continue
        grade=lambda p:metric(p,target)
        actual=[records[v] for v in cfg['lookup'][tag]]
        for name,cmp,base in [('triple',step['anchors'],step['anchors']['direct']['answers']),
                             ('combined',step['combined'],actual)]:
            assert len(cmp['top'])==len(cmp['cos'])==len(base)==3
            for n,(idx,t,sim,a) in enumerate(zip([0,3,6],cmp['top'],cmp['cos'],base,strict=True)):
                assert type(t) is bool and .99<sim<1.01
                compare_both(stats,name,step['outputs'][idx],a,t,sim,loc+[384,tag,n],grade)
    assert len(got)==28 and got.keys()==set(app.COLS)
    ref={}
    for name in app.NATIVE:ref['direct.'+name]=(got[name],got[app.native(name)])
    old=prior['levels'][1]
    assert old['k']==384
    for label,index in zip(app.REPEAT,(9,10,11,0),strict=True):
        ref['repeat.'+label]=(got[label],old['direct']['answers'][index])
    for label in app.REPLAY:
        arm=label.split('.')[-1]
        idx=table[int(arm[1]) if arm!='B' else 0][arm[0]]
        ref['replay.'+label]=(got[label],old['results']['GG']['outputs'][idx])
    return got,ref


def score_record(outputs,pairs,columns,items):
    target,other=items
    def values(a):
        v,s,g=metric(a['pred'],target)
        _,r,h=metric(a['pred'],other)
        return [s,g,r,h,int(v is None),int(a['capped']),int(a['margin']==0),int(0 in a['gaps'])]
    def change(a,b):
        u=metric(a['pred'],target);v=metric(b['pred'],target)
        x=[a['pred']!=b['pred'],u[0]!=v[0],u[1]!=v[1],u[2]!=v[2],
           a['generated']!=b['generated'],a['tokens'][0]!=b['tokens'][0],a['tokens']!=b['tokens'],
           a['capped']!=b['capped'],a!=b,(0 in a['gaps'])!=(0 in b['gaps'])]
        return list(map(int,x))
    assert set(pairs)==set(columns)
    y=[values(outputs[t]) for t in app.COLS]
    c=[change(*pairs[t]) for t in columns]
    result=dict(zip(app.FIELDS,map(list,zip(*y)),strict=True))
    result['changes']=dict(zip(app.DIFF,map(list,zip(*c)),strict=True))
    return result


def generate(work,key):
    if key not in app.KEYS+app.SMOKE:raise KeyError(key)
    for job in plan([key]):checked(job,work)
    s=read(work/key/'spec.json')
    dev=key in app.SMOKE
    src='mx'+key[2:]
    layout='ez'+key[2:]
    rank='rk'+key[2:]
    det=rank[:-1]+'3'
    parents=(src,rank,det,layout)
    assert s['model']==key[-1]+'b' and s['dataset']=='cord' and s['smoke']==dev
    assert s['backend']=='math' and s['direct_backend']=='default_sdpa'
    assert tuple(s['widths'])==app.WIDTHS and tuple(s['orders'])==app.RANKS
    assert tuple(s['direct'])==app.LABELS and s['prefix']==123
    assert (s['source'],s['rank'],s['retriever'],s['layout_key'])==parents
    assert s['parents']=={k:digest(work/k/'spec.json') for k in parents}
    old=read(work/src/'spec.json')
    assert s['versions']==old['versions'] and s['eos']==old['eos'] and s['cap']==old['cap']==24
    assert old['sources'].items()<=s['sources'].items()
    assert set(s['sources'])-set(old['sources'])=={'suffix_'+t+'.py' for t in ('design','run','pack')}
    tasks,desc,index=inventory(work,'cord',s['split'])
    if dev:tasks=tasks[:1]
    assert len(tasks)==s['blocks']==(1 if dev else 186) and s['questions']==8*len(tasks)
    assert s['stats']==desc==old['stats'] and s['index']==index==old['index']
    mapping={u:i for i,u in enumerate(sorted(k for k,_ in tasks))}
    assert len(mapping)==len(tasks)
    links=list(app.LINKS)
    stats=dict(official=0,triple=Counter(),combined=Counter(),exceptions=[])
    rows=[]
    for i,(uid,pair) in enumerate(tasks):
        b,prev,sal,detector,controls=[read(item(work,k,i)) for k in (key,*parents)]
        assert uid==b['key']==prev['key']==sal['key']==detector['key']==controls['key']
        assert math.isfinite(b['seconds']) and b['seconds']>0
        assert b['uids']==prev['uids']==sal['uids']==detector['uids']==controls['uids']==[o['uid'] for o in pair]
        assert b['value']==prev['value']==sal['value']
        assert b['parents']=={k:digest(item(work,k,i)) for k in parents}
        assert prev['parents']=={k:b['parents'][k] for k in (rank,det,layout)}
        assert sal['detector']==(None if rank==det else b['parents'][det])
        equal=len(set(amount(r['totals'][0]) for r in pair))==1
        assert len(b['galleries'])==2
        group=mapping[uid]
        for f,(v,base,d) in enumerate(zip(b['galleries'],prev['galleries'],detector['orders'],strict=True)):
            assert d['flip']==f and v['meta']==base['meta']
            q=geometry(v['configs'],sal['weights'][::1-2*f],base['configs'])
            assert len(v['answers'])==4
            assert v['meta']==controls['galleries'][f]['meta']
            for j,(cur,orig) in enumerate(zip(v['answers'],base['answers'],strict=True)):
                text=request('cord',pair,*divmod(j,2))
                signature=sha256(text.encode()).hexdigest()
                user=sal['orders'][f]['prompts'][j]
                assert cur['prompt_sha']==signature==user['prompt_sha']
                assert cur['key']==j and cur['user_sha']==sha256(str(user['user']).encode('ascii')).hexdigest()
                assert cur['pack']==user['pack'] and cur['pack'].get('ids',False)==dev
                assert all(cur[k]==orig[k] for k in ('key','prompt_sha','user_sha','pack'))
                loc=[f,j]
                layout_ref=controls['galleries'][f]['answers'][j]
                assert cur['pack']==layout_ref['pack']
                assert coordinates(cur['pack'])==coordinates(orig['pack'])
                diagnostics(s,cur,layout_ref,stats)
                if dev:assert cur['sanity']['official']['stock']['max_abs']==0
                y=(j//2)^(j%2)
                slot=request_choice(text,d['signals'])
                a,c=extract(s,cur,orig,q,loc,pair[y],stats)
                scores=score_record(a,c,links,(pair[y],pair[1-y]))
                rows.append(dict(group=group,display=f,prompt=j,slot=slot,annotated=y^f,same=equal,**scores))
    result=dict(name=key,groups=len(tasks),columns=list(app.COLS),links=links,
                examples=sorted(rows,key=lambda r:r['group']))
    app.validate(result,dev)
    if dev:
        assert stats['official']==8 and stats['triple']['comparisons']==stats['combined']['comparisons']==48
        for name in ('repeat','direct','replay'):
            cols=[j for j,k in enumerate(links) if k.startswith(name+'.')]
            stats[name+'_drift']=dict(rows=8*len(cols),**{k:sum(r['changes'][k][j] for r in rows for j in cols)
                                         for k in app.DIFF})
        stats['native_disagreement']={g:app.directions(rows,g) for g in ('score','exact')}
        for g,tag in [('score','grade'),('exact','exact')]:
            merged=stats['native_disagreement'][g]['by_row']
            for way in ('split_only','direct_only'):
                assert stats['combined'][tag+'_'+way]==sum(v[way] for v in merged.values())
        stats['earlier']={g:app.old_control(rows,g) for g in ('score','exact')}
        stats['misses']=sum(r['slot']!=r['annotated'] for r in rows)
        return result,dict(name=key,sanity=True,**stats)
    return result,app.summary(result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=app.SMOKE+app.KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    a=p.parse_args()
    os.umask(0o077)
    for key in a.keys:
        out,summary=generate(a.work,key)
        if key in app.SMOKE:
            print(json.dumps(summary,indent=2,allow_nan=False))
            continue
        path=a.work/'graded'/app.DATA.name/(key+'.json.gz')
        store_grade(out,path)
        assert out==app.read(path)
        if a.require_identical:assert out==app.read(app.DATA/path.name)
        print(key,summary['traces'],summary['drift'])


if __name__=='__main__':main()
