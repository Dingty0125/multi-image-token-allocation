"""Regenerate natural two-page grades, links, positions and all twelve ordered page masks."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
from collections import defaultdict,Counter
import argparse,math,json,os
import numpy as np
from analysis import document_mix as app,checked_preview as links
from . import execution,preview,repeats
from .score import read,digest,item,plan,checked,store_grade
from .geometric import check_sha
from document_mix_design import design


@lru_cache(None)
def spatial():
    coord=np.array([divmod(i,24) for i in range(768)])
    dist=np.sum((coord[:,None,:]-coord[None,:,:])**2,axis=-1)
    remaining=set(range(768))
    near=-((2*coord-[31,23])**2).sum(-1)
    q=[]
    while remaining:
        i=max(remaining,key=lambda v:(near[v],-v))
        near=dist[i] if not q else np.minimum(near,dist[i])
        remaining.remove(i)
        q.append(i)
    return tuple(q)


def verify_masks(actual,weights):
    assert len(actual)==2
    ranked={'S':[sorted(range(768),key=lambda i:(-w[i],i)) for w in weights],
            'G':[spatial()]*2}
    for d,masks in enumerate(actual):
        assert masks==design(weights,d) and set(masks)==set(app.NAMES)
        for label,ids in masks.items():
            width,tag=label.split('.')
            width=int(width)
            if tag=='O':
                counts=[width//8]*2
                counts[d]*=7
            elif tag=='Paid':counts=[width//2+96]*2
            else:counts=[width//2]*2
            kind=tag if tag not in ('O','Paid') else 'SS'
            expect=sorted(i+768*j for j,c in enumerate(counts) for i in ranked[kind[j]][j][:c])
            assert ids==expect==sorted(set(ids)) and len(ids)==sum(counts)
            assert len(ids)==width+192*int(tag=='Paid')
            if tag!='O':assert ids==actual[1-d][label]
            if width==192:assert set(ids)<set(masks['768.'+tag])
    return True


@lru_cache(None)
def position(full_length):
    assert full_length>1553
    all_pos=[(u,)*3 for u in range(15)]
    all_pos.extend((15,15+j//24,15+j%24) for j in range(768))
    all_pos.extend([(47,)*3,(48,)*3])
    all_pos.extend((49,49+j//24,49+j%24) for j in range(768))
    all_pos.extend((81+j,)*3 for j in range(full_length-1553))
    assert len(all_pos)==full_length
    return np.asarray(all_pos,dtype='<i8').T


def position_hash(pack,mask):
    z=position(pack['full_len'])
    assert pack['start']==15 and pack['end']==z[0,-1]
    assert sha256(z.tobytes(order='C')).hexdigest()==pack['pos_sha']
    ids=sorted(list(range(15))+[783,784]+list(range(1553,z.shape[1]))+[i+15+2*(i//768) for i in mask])
    assert len(ids)==len(set(ids))==len(mask)+z.shape[1]-1536
    return sha256(z[:,ids].tobytes(order='C')).hexdigest()


def valid(rec,eos):
    tokens=rec['tokens']
    assert 1<=len(tokens)==rec['generated']<=32
    assert all(type(i) is int and i>=0 for i in tokens)
    assert not set(tokens[:-1]).intersection(eos)
    assert rec['capped']==(tokens[-1] not in eos) and (not rec['capped'] or len(tokens)==32)
    assert math.isfinite(rec['margin']) and rec['margin']>=0 and type(rec['pred']) is str


def control(dev,src,eos):
    x=dev['official']
    for k in ('joint','separate'):valid(dev[k],eos)
    assert stripped(src['answers']['dense'])==dev['separate']
    assert x['generated']==x['manual']==dev['joint']['tokens'] and x['same'] and x['top1']
    assert x['exact_vision'] and x['visual_cos']>.999 and x['cos']>.99
    assert x['official_x']==x['manual_x']==dev['joint_sha']
    assert x['pred'].items()<=dev['joint'].items()
    assert sorted(x['eos'])==eos and len(x['steps'])==len(x['generated'])
    for k in ('joint_sha','single_sha','visual_sha'):check_sha(dev[k])
    return dict(first_match=True,cos=x['cos'],max_abs=x['max_abs'],features_changed=dev['joint_sha']!=dev['single_sha'],
                text_changed=dev['joint']['pred']!=dev['separate']['pred'],
                tokens_changed=dev['joint']['tokens']!=dev['separate']['tokens'])


def stripped(r):
    return {k:r[k] for k in ('pred','generated','margin','capped','tokens')}


def changes(results,old,labels):
    values={k:[] for k in app.DIFF}
    for name,source in app.OVERLAP.items():
        x=stripped(results[name])
        y=stripped(old[source])
        diff=dict(text=x['pred']!=y['pred'],length=x['generated']!=y['generated'],
                  first_token=x['tokens'][0]!=y['tokens'][0],tokens=x['tokens']!=y['tokens'],
                  trace=x!=y,margin=x['margin']!=y['margin'])
        if labels is not None:
            for k,(a,b) in execution.marks([x,y],labels).items():diff[k]=a!=b
        for k,v in diff.items():values[k].append(int(v))
    return values


def classes(items):
    """First row with this input, or with this joint (input,trace) signature."""
    result={}
    return [result.setdefault(x,j) for j,x in enumerate(items)]


def score_one(rec,prior,decision,ref,smoke,masks,spec,meta,counter):
    assert rec['qid']==ref['qid']==prior['qid']==decision['qid']
    assert rec['qsha']==ref['qsha']==prior['qsha']==decision['question_sha']
    assert rec['pack']==prior['pack'] and rec['pack'].get('ids',False)==smoke
    assert rec['short']==prior['small']==decision['small']
    slot,tie=preview.check(rec['short'],96,smoke)
    assert slot==rec['slot'] and set(rec['answers'])==set(app.NAMES)
    answers=rec['answers']
    ids=[];traces=[];out=[]
    for name in app.NAMES:
        v=answers[name]
        mask=masks[slot][name]
        if name in app.OVERLAP:assert mask==prior['answers'][app.OVERLAP[name]]['ids']
        valid(v,spec['eos'])
        assert v['pos_sha']==position_hash(rec['pack'],mask)
        counter['calls']+=1
        counter['tok']+=v['generated']
        ids.append(tuple(mask))
        traces.append((tuple(mask),repeats.stamp(stripped(v))))
        out.append(v)
    delta=changes(answers,prior['answers'],None if smoke else ref['labels'])
    if smoke:
        assert not sum(delta['trace'])
        meta.update(control(rec['checks'],prior,spec['eos']))
        meta['overlap']=len(delta['trace'])
        return {}
    assert not rec['checks']
    return dict(slot=slot,choice_tie=tie,target=ref['page'],changes=delta,
                same_input=classes(ids),same_trace=classes(traces),**execution.marks(out,ref['labels']))


def generate(root,key,archived=None):
    assert key in (app.KEY,app.DEV)
    dev=key==app.DEV
    for t in plan([key]):checked(t,root)
    spec=read(root/key/'spec.json')
    pa,pw,mp=('pa'+key[2:],'pw'+key[2:],'mpp'+key[2:])
    parent,parts=execution.controls(root,pa)
    assert spec['source']==pa and spec['parents']=={k:digest(root/k/'spec.json') for k in (pa,pw,mp)}
    assert spec['index']==parent['index'] and spec['versions']==parent['versions']
    assert spec['smoke']==dev and parent['sources'].items()<=spec['sources'].items()
    assert set(spec['sources'])-set(parent['sources'])=={'document_mix.py','document_mix_design.py','ordinary_proof3.py'}
    assert tuple(spec['procedures'])==app.NAMES and spec['cap']==32 and spec['preview']==192
    assert spec['eos']==sorted(set(spec['eos'])) and spec['eos']
    assert spec['questions']==parent['questions']==(1 if dev else 834)
    assert len(parts)==spec['blocks']==(1 if dev else 173)
    sources={}
    db=app.DATA.parent if archived is None else archived
    prior,z=execution.actual(root,pa)
    assert z['questions']==spec['questions']
    if not dev:
        sources=links.check(db)['ordered']
        assert links.digest(prior)==sources['execution/paeval3.json.gz']
        decisions=preview.generate(root,pw,'3')[0]
        assert links.digest(decisions)==sources['preview/pweval3.json.gz']
        repeated=repeats.reconstruct(root)
        assert links.digest(repeated)==sources['execution/repeats.json.gz']
    stats=Counter()
    info={}
    groups={name:j for j,name in enumerate(sorted(c['key'] for c in parts))}
    rows=[]
    galleries={}
    for i,block in enumerate(parts):
        r=read(item(root,key,i))
        earlier=read(item(root,pa,i))
        route=read(item(root,pw,i))
        orig=read(item(root,mp,i))
        assert r['key']==earlier['key']==route['key']==orig['key']==block['key']
        assert r['parents']=={k:digest(item(root,k,i)) for k in (pa,pw,mp)}
        assert math.isfinite(r['seconds']) and r['seconds']>0
        stats['seconds']+=r['seconds']
        for g,b,q,p,d in zip(block['galleries'],r['galleries'],earlier['galleries'],route['galleries'],
                             orig['galleries'],strict=True):
            pair=tuple(g['pages'])
            assert pair==tuple(d['pages']) and pair not in galleries
            galleries[pair]=len(galleries)
            verify_masks(b['masks'],d['metadata']['weights'])
            for who,v,pr,choice in zip(g['items'],b['questions'],q['questions'],p['questions'],strict=True):
                current=score_one(v,pr,choice,who,dev,b['masks'],spec,info,stats)
                if not dev:
                    rec=dict(group=groups[block['key']],gallery=galleries[pair],**current)
                    rows.append((rec,(pair,who['qsha']),[v['answers'][t]['tokens'] for t in app.NAMES]))
    assert len(galleries)==(1 if dev else 184) and stats['calls']==12*spec['questions']
    diagnostics=dict(name=key,groups=len(parts),questions=spec['questions'],galleries=len(galleries),**stats,**info)
    if dev:return None,diagnostics
    rows.sort(key=lambda p:p[0]['group'])
    bucket=defaultdict(list)
    for j,(r,sig,_) in enumerate(rows):bucket[sig].append(j)
    dup=[]
    for ix in bucket.values():
        if len(ix)==1:continue
        u,v=ix
        changed=[k for k,a,c in zip(app.NAMES,rows[u][2],rows[v][2],strict=True) if a!=c]
        dup.append(dict(rows=ix,token_changes=changed))
    assert [a['rows'] for a in repeated['duplicates']]==[a['rows'] for a in dup]
    obj=dict(name=key,groups=len(parts),galleries=len(galleries),arms=list(app.NAMES),
             prior=list(app.PREVIOUS),duplicates=dup,sources=sources,rows=[v[0] for v in rows])
    app.validate(obj)
    app.reconcile(obj,db)
    return obj,diagnostics


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=(app.KEY,app.DEV))
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    os.umask(0o077)
    data=args.work/'graded'
    obj,checks=generate(args.work,args.key,data)
    if obj is not None:
        dst=data/app.DATA.name/(args.key+'.json.gz')
        store_grade(obj,dst)
        assert app.read(dst)==obj
    print(json.dumps(checks,indent=2,allow_nan=False))
