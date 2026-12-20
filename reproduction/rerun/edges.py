"""Restore ordinary-equivalence rectangles from original paired experiments, screen and replay."""
import argparse
from collections import Counter
import math
from hashlib import sha256
from pathlib import Path
import os
import re

from .score import plan,checked,read,item,digest,inventory,selection,request,score,grade,store_grade
from .rates import get_questions
from analysis import edges as a
from edge_design import setting,planned,required
from native_pairs_design import orientation


def physical(weights,n):
    k=384 if n==768 else 288
    assert n in (384,768)
    ranks=[]
    for side,w in enumerate(weights):
        assert len(w)==n and all(math.isfinite(x) and x>=0 for x in w)
        ranks.append(sorted(range(n),key=lambda t:-w[t]))
    levels=[k//2,k//8,7*k//8]
    gaps=[{t:weights[j][p[t-1]]-weights[j][p[t]] for t in levels} for j,p in enumerate(ranks)]
    cfg=setting(n)
    masks=planned(weights)
    assert len(masks)==9 and len(set(map(tuple,masks)))==9 and cfg['k']==k
    assert len(cfg['actions'])==21 and len(set(map(tuple,cfg['actions'])))==21
    # Independent reconstruction from the original ranks, both preview decisions,
    # both changed counts and all four arms.
    coverage=set()
    for d in (0,1):
        other=1-d
        for key in a.ARMS:
            change=key in 'OC'
            target=7*k//8 if change else k//2
            b=7*k//8 if key in 'MO' else k//2
            for j,side in enumerate([None,d,other]):
                row=cfg['lookup'][d][key][j]
                coverage.add(row)
                ix,x,y=cfg['actions'][row]
                assert x+y==k and [x,y][d]==b
                assert cfg['masks'][ix]==[[target,k-target][d],-1 if side is None else side]
                correct=set()
                for s in (0,1):
                    t=[target,k-target][s^d]
                    z=ranks[s][:t]
                    if s==side:z=z[:-1]+[ranks[s][t]]
                    correct.update(s*n+u for u in z)
                assert sorted(correct)==masks[ix]
    assert coverage==set(range(21))
    return cfg,masks,gaps


def reader(d,answers,masklist,form,eos,seq,c,codebook,reverse=False,ix=None):
    n=d['n']
    depth={'3b':36,'7b':28}[d['model']]
    ck=answers['check']
    assert ck['cut']==18+form['k'] and ck['seq']==seq
    assert ck['layers']==depth and ck['verified']==2*depth
    assert ck['hooks']==(depth*ck['steps'] if d['smoke'] else 0)
    rows=answers['answers']
    assert ck['steps']==max(t['generated'] for t in rows)
    actions=form['actions'] if ix is None else [form['actions'][ix]]
    assert len(rows)==len(actions)
    counts=[]
    for i,x,y in actions:
        m=masklist[i]
        assert x+y==len(m)
        counts.append([sum(t<n for t in m),sum(t>=n for t in m)])
    assert ck['active']==counts[::(-1 if reverse else 1)]
    ordered=rows[::(-1 if reverse else 1)]
    for y in ordered:validate(y,d['cap'],eos,c,codebook)
    return ordered


def validate(y,limit,eos,c,codebook):
    tok=tuple(y['tokens'])
    assert 1<=len(tok)<=limit and len(tok)==y['generated']==len(y['gaps'])
    assert all(type(t)==int and t>=0 and t not in eos for t in tok[:-1])
    assert type(tok[-1])==int and tok[-1]>=0 and eos
    assert type(y['capped'])==bool and y['capped']==(tok[-1] not in eos)
    assert not y['capped'] or len(tok)==limit
    assert y['margin']==y['gaps'][0] and all(math.isfinite(g) and g>=0 for g in y['gaps'])
    assert codebook.setdefault(tok,(y['pred'],y['capped']))==(y['pred'],y['capped'])
    c['generations']+=1
    c['any_tie']+=int(min(y['gaps'])==0)
    c['first_tie']+=int(not y['margin'])
    c['capped']+=int(y['capped'])


def verify_group(spec,gal,weights,visual,original,prompts,c,lookup):
    doc=spec['dataset']=='mp'
    n=spec['n']
    cfg,ids,gaps=physical(weights,n)
    assert gal['ids']==ids and cfg==spec['settings']
    assert gal['visual']==visual
    eos=set(gal['eos'])
    replay='screen' in spec
    if replay:
        assert gal['eos']==original['eos'] and len(gal['answers'])==len(original['answers'])
    assert len(gal['answers'])==len(prompts)
    ans=[]
    active=0
    for j,(z,prompt) in enumerate(zip(gal['answers'],prompts,strict=True)):
        if replay:
            prior=original['answers'][j]
            if not prior['checks']['actions']:
                assert z==dict(key=prior['key'],skipped=True)
                ans.append(None)
                continue
            assert all(z[k]==prior[k] for k in ['user_sha','prompt_sha','key','pack','checks'])
        active+=1
        assert z['key']==prompt['key'] and z['user_sha']==prompt['user_sha']
        assert re.fullmatch('[a-f0-9]{64}',z['prompt_sha'])
        if not doc:assert z['prompt_sha']==prompt['prompt_sha']
        for k in ('text_sha','full_len','pos_sha','end','start'):
            assert z['pack'][k]==prompt['pack'][k]
        seq=z['pack']['full_len']-2*n+cfg['k']
        def inspect(y,reverse=False,ix=None):
            return reader(spec,y,ids,cfg,eos,seq,c,lookup,reverse,ix)
        forward=inspect(z['group'])
        check=z['checks']
        if not replay:
            assert check==required(forward,cfg,spec['smoke'])
            c['triggered_requests']+=int(bool(check['targets']))
            c['triggered_orientations']+=len(check['targets'])
        recheck=replay or spec['smoke']
        assert recheck==(z['reverse'] is not None)
        assert len(z['single'])==(len(check['masks']) if recheck else 0)
        result=dict(forward=forward)
        if recheck:
            reverse=inspect(z['reverse'],True)
            if spec['smoke']:assert reverse==forward
            result.update(reverse=reverse,plain={},single={})
            for row,h in zip(z['single'],check['masks'],strict=True):
                assert h==row['mask']
                want=[t for t in check['actions'] if cfg['actions'][t][0]==h]
                assert want==[v['action'] for v in row['checked']]
                for v in row['checked']:
                    t=v['action']
                    result['single'][t]=inspect(v['value'],ix=t)[0]
                plain=row['plain']
                assert plain['check']==dict(visual=cfg['k'],total=seq)
                pred,=plain['answers']
                validate(pred,spec['cap'],eos,c,lookup)
                result['plain'][h]=pred
            assert sorted(result['single'])==check['actions']
            c['requests_confirmed']+=1
        ans.append(result)
    expected=9*(18+cfg['k'])*{'3b':36864,'7b':57344}[spec['model']]
    assert gal['kv']==(expected if active else 0)
    return ans,gaps


def orient(src,cfg,d,annotation,label,first,second,checks,gaps,smoke,pending):
    def mark(y):
        if src=='mp':
            g=grade(y['pred'],label)
            return g['anls'],int(g['correct'])
        g=score(src,y['pred'],label)
        return int(g['correct']),int(g['strict'])
    book={}
    def encode(y):
        identifier=book.setdefault(tuple(y['tokens']),len(book))
        return [identifier,*mark(y),int(y['capped']),min(y['gaps'])]
    k=cfg['k']
    arms=cfg['lookup'][d]
    def table(bank):
        return {name:[encode(bank[ix]) for ix in arms[name]] for name in a.ARMS}
    both=d in checks['targets'] and not pending
    e=dict(chosen=d,annotated=annotation,batch=table(first['forward']),
           single={},plain={},again={},reverse={},trigger=d in checks['targets'],
           gaps=[gaps[d][k//2],gaps[1-d][k//2],gaps[d][7*k//8],gaps[1-d][k//8]])
    if both:
        assert second is not None
        e.update(single=table(second['single']),again=table(second['forward']),reverse=table(second['reverse']))
        e['plain']={key:[encode(second['plain'][cfg['actions'][ix][0]]) for ix in arms[key]] for key in ('B','O')}
    return e


def source_questions(root,key,cfg):
    src=cfg['dataset'];smoke=cfg['smoke']
    doc=src=='mp'
    base=cfg['source']
    if doc:
        blocks=selection(read(root/'mp_data/index.json')['rows'],smoke,0,int(smoke))
        groups=[(x['key'],x['galleries']) for x in blocks]
    else:
        groups=inventory(root,src,cfg['split'])[0]
        if smoke:groups=groups[:1]
    assert len(groups)==cfg['blocks']
    mapping={uid:i for i,uid in enumerate(sorted(t for t,v in groups))}
    for i,(uid,names) in enumerate(groups):
        parent=read(item(root,base,i))
        dec=read(item(root,base[:-1]+'3',i))
        assert parent['key']==uid==dec['key']
        queries=list(get_questions(root,src,names,i,dec))
        packed=[]
        history=None
        if not doc and not smoke:
            history=read(item(root,'m'+base[1:],i))
            assert history['key']==uid and history['parent']==digest(item(root,base,i))
        for f,items in enumerate(queries):
            prompts=[]
            if doc:
                gal=parent['galleries'][f]
                meta=gal['metadata']
                weights=meta['weights'];visual=meta['visual']
                for q,(qid,d,y,refs) in zip(gal['questions'],items,strict=True):
                    assert q['qid']==qid
                    prompts.append(dict(key=qid,user_sha=q['user_sha'],pack=q['pack'],history=q['main']))
            else:
                weights=parent['weights'][::1-2*f];visual=parent['value'][::1-2*f]
                for j,(q,r) in enumerate(zip(parent['orders'][f]['prompts'],items,strict=True)):
                    assert r[0]==j
                    text=request(src,names,*divmod(j,2))
                    prior=history['orders'][f]['cases'][j]['answers']['text'] if history is not None else None
                    prompts.append(dict(key=j,user_sha=sha256(str(q['user']).encode('ascii')).hexdigest(),
                                        prompt_sha=sha256(text.encode()).hexdigest(),pack=q['pack'],history=prior))
            packed.append((items,weights,visual,prompts))
        yield i,uid,mapping[uid],packed


def pack(root,key):
    assert re.fullmatch(r'e[23][hcd](sm|eval)[37]',key)
    for task in plan([key]):checked(task,root)
    spec=read(root/key/'spec.json')
    replay='screen' in spec
    assert replay==(key[1]=='3')
    initial=spec.get('screen',key)
    before=read(root/initial/'spec.json')
    src=spec['dataset']
    sm=spec['smoke']
    pending=not replay and not sm
    assert spec['cap']==(32 if src=='mp' else 24) and spec['backend']=='math'
    assert spec['n']==(768 if src=='mp' else 384)
    assert spec['settings']==setting(spec['n'])
    counts={v:Counter() for v in (initial,key)}
    rows=[]
    codebook={}
    for i,uid,group,stuff in source_questions(root,key,spec):
        raw=read(item(root,initial,i))
        current=read(item(root,key,i))
        assert uid==raw['key']==current['key']
        assert raw['parent']==current['parent']==digest(item(root,spec['source'],i))
        counts[key]['seconds']+=current['seconds']
        if replay:counts[initial]['seconds']+=raw['seconds']
        for f,(first,other,inputs) in enumerate(zip(raw['galleries'],current['galleries'],stuff,strict=True)):
            qs,weights,visual,prompts=inputs
            group0,gaps=verify_group(before,first,weights,visual,None,prompts,counts[initial],codebook)
            group1=group0
            if replay:group1,_=verify_group(spec,other,weights,visual,first,prompts,counts[key],codebook)
            for j,(q,x,y) in enumerate(zip(qs,group0,group1,strict=True)):
                marker,d,t,label=q
                z=first['answers'][j]
                assert marker==z['key']
                cell=orient(src,spec['settings'],d,t,label,x,y,z['checks'],gaps,sm,pending)
                cell.update(group=group,display=f if src!='mp' else 0,
                            selected_example=bool(not sm and src=='photo' and i==118))
                previous=prompts[j]['history']
                if previous is not None:
                    old=orientation(d)
                    c=counts[initial]
                    for arm in a.ARMS:
                        idx=spec['settings']['lookup'][d][arm][0]
                        new=x['forward'][idx]
                        r=previous[old[arm]]
                        c['historical']+=1
                        c['drift']+=int(r['pred']!=new['pred'])
                        c['margin_drift']+=int(r['margin']!=new['margin'])
                rows.append(cell)
    assert len(rows)==spec['questions']
    result=dict(name=key,dataset=src,smoke=sm,pending=pending,index=list(a.ARMS),policies=list(a.NAMES),rows=rows)
    a.check(result)
    return result,counts


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+')
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    os.umask(0o077)
    for key in args.keys:
        data,counts=pack(args.work,key)
        where=args.work/'graded'/'edges'/(key+'.json.gz')
        store_grade(data,where)
        assert data==a.load(where)
        print(key,counts)
