"""Validate each reflected traversal, all raw answers, detector slots and the mixed GG replay."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import argparse,os,json,math
import numpy as np
from functools import lru_cache
from analysis import grid_ties as app
from .encoding import validate_level,geo,metric,compare
from .score import read,digest,item,inventory,request,request_choice,plan,checked,store_grade,amount
from .mixed import diagnostics
from .display_check import coordinates
from fraction_design import schedule
from grid_design import traversal,design


def orders():
    """Independent max-min search with explicit priorities in the ORIGINAL coordinates."""
    grid=np.asarray([divmod(i,16) for i in range(384)])
    d=((grid[:,None,:]-grid[None,:,:])**2).sum(-1)
    center=((2*grid-[23,15])**2).sum(-1)
    out={}
    for tag,dr,dc in [('G',1,1),('H',1,-1),('V',-1,1),('X',-1,-1)]:
        tie=[(dr*int(r),dc*int(c)) for r,c in grid]
        remain=set(range(384))
        nearest=-center
        ranking=[]
        while remain:
            j=min(remain,key=lambda i:(-nearest[i],*tie[i]))
            nearest=d[j].copy() if not ranking else np.minimum(d[j],nearest)
            ranking.append(j)
            remain.remove(j)
        assert sorted(ranking)==list(range(384)) and tuple(ranking)==traversal(tag)
        out[tag]=ranking
    def pairwise(rank):return d[np.ix_(rank,rank)]
    for v in out.values():
        assert np.array_equal(pairwise(out['G']),pairwise(v))
        assert np.array_equal(center[out['G']],center[v])
    return out


@lru_cache(None)
def geometry():
    ranks=orders()
    expected=design()
    for k,q in zip(app.WIDTHS,expected,strict=True):
        assert q['k']==k and q['schedule']==schedule(384,k)
        wanted=[]
        for t in app.RANKS:
            for n in (k//2,7*k//8,k//8):
                m=sorted(ranks[t][:n])+sorted(384+v for v in ranks[t][:k-n])
                assert m==sorted(set(m)) and len(m)==k
                wanted.append(m)
        assert wanted==q['images'] and len(set(map(tuple,wanted)))==12
    return expected


def extract(s,cur,prior,cfg,loc,target,stats):
    dev=s['smoke'];length=cur['pack']['full_len']
    got={};ref={}
    for q,v in zip(cur['levels'],cfg,strict=True):
        k=v['k'];assert k==q['k']
        main=q['direct']
        geo.direct(main,len(v['images']),length-768+k,s['eos'])
        records=main['answers']
        assert set(q['results'])==set(app.RANKS)
        for i,tag in enumerate(app.RANKS):
            step=q['results'][tag]
            validate_level(step,v,s,length)
            for j,arm in enumerate(app.WIDE):
                got[f'{k}.{tag}.{arm}']=records[i*3+j]
            for t in (('n1','f1') if k==96 else ('n4',)):
                table=v['schedule']['lookup']['fixed' if t.startswith('f') else 'native']
                for arm in app.ARMS:
                    side=0 if arm=='B' else int(arm[1])
                    ix=table[side][arm[0]]
                    got[f'{t}.{tag}.{arm}']=step['outputs'][ix]
            if not dev:
                assert not step['combined']
                continue
            grade=lambda p:metric(p,target)
            for name,cmp,base in [('triple',step['anchors'],step['anchors']['direct']['answers']),
                                 ('combined',step['combined'],records[i*3:i*3+3])]:
                assert len(cmp['top'])==len(cmp['cos'])==len(base)==3
                for n,(idx,t,sim,a) in enumerate(zip([0,3,6],cmp['top'],cmp['cos'],base,strict=True)):
                    assert type(t) is bool and .99<sim<1.01
                    compare(stats,name,step['outputs'][idx],a,t,sim,loc+[k,tag,n],grade)
        old=prior['levels'][int(k==384)]
        assert old['k']==k
        for j,arm in enumerate(app.WIDE):
            label=f'{k}.G.{arm}'
            ref['repeat.'+label]=(got[label],old['direct']['answers'][9+j])
        for t in (('n1','f1') if k==96 else ('n4',)):
            tab=v['schedule']['lookup']['fixed' if t=='f1' else 'native']
            for arm in app.ARMS:
                side=0 if arm=='B' else int(arm[1])
                label=f'{t}.G.{arm}'
                ref['replay.'+label]=(got[label],old['results']['GG']['outputs'][tab[side][arm[0]]])
    assert len(got)==108 and got.keys()==set(app.COLS)
    for label in app.DIRECT:
        ref['direct.'+label]=(got[label],got[app.native(label)])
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
    assert (s['source'],s['rank'],s['retriever'],s['layout_key'])==parents
    assert s['parents']=={k:digest(work/k/'spec.json') for k in parents}
    old=read(work/src/'spec.json')
    assert s['versions']==old['versions'] and s['eos']==old['eos'] and s['cap']==old['cap']==24
    assert old['sources'].items()<=s['sources'].items()
    assert set(s['sources'])-set(old['sources'])=={'grid_'+t+'.py' for t in ('design','run','pack')}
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
            q=v['configs']
            assert q==geometry() and len(v['answers'])==4
            assert v['meta']==controls['galleries'][f]['meta']
            assert [p['images'][:3] for p in q]==[p['images'][9:12] for p in base['configs']]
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
        assert stats['official']==8 and stats['triple']['comparisons']==stats['combined']['comparisons']==192
        for name in ('repeat','direct','replay'):
            cols=[j for j,k in enumerate(links) if k.startswith(name+'.')]
            stats[name+'_drift']=dict(rows=8*len(cols),**{k:sum(r['changes'][k][j] for r in rows for j in cols)
                                         for k in app.DIFF})
        stats['native_disagreement']={g:app.directions(rows,g) for g in ('score','exact')}
        stats['earlier_GG']={g:app.old_control(rows,g) for g in ('score','exact')}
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
