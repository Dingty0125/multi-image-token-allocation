"""Recover approved timing values and grades from individual ordinary runs."""
from pathlib import Path
from collections import Counter
import argparse
import math
from .score import read,digest,item,doc_choice,grade,selection,plan,checked,store_grade
from .preview import check
from analysis import execution as a
from fraction_design import planner,schedule
from preview_design import METHODS,CONTRASTS,REPS,permutations,procedure
from mp_design import tasks

KV3=36864


def controls(root,key):
    for job in plan([key]):checked(job,root)
    smoke=key in ('ptsm3','pasm3')
    timing=key in ('ptsm3','ptdev3')
    spec=read(root/key/'spec.json')
    assert (spec['smoke'],spec['timing'])==(smoke,timing)
    assert tuple(spec['procedures'])==METHODS==a.ARMS and tuple(x+'-'+y for x,y in CONTRASTS)==a.TERMS
    assert spec['repeats']==(4 if timing else 1) and spec['cap']==(4 if timing else 32)
    assert spec['model']=='3b'
    parent=read(root/spec['source']/'spec.json')
    assert parent['versions']==spec['versions']
    idx=root/'mp_data/index.json'
    assert spec['index']==digest(idx)==parent['index']
    rows=read(idx)['rows']
    if timing:parts=tasks(rows,'dev',limit=int(smoke))
    else:parts=selection(rows,smoke,0,int(smoke))
    assert len(parts)==spec['blocks']
    return spec,parts


def checks(name,k,p,d,ids,levels):
    assert (k,p)==procedure(name)
    if name=='dense':
        assert k==1536 and d is None and ids is None
        return
    policy=name[0]
    assert p==dict(B=0,S=192,L=384)[policy] and int(name[1:])==k+p
    if policy=='B':assert d is None
    else:assert d in (0,1)
    cfg=levels[k//192-1]
    assert cfg['k']==k and ids==cfg['ids'][1+d if p else 0]


def timing(root,key):
    spec,parts=controls(root,key)
    assert spec['timing'] and REPS==4 and len(parts)==spec['questions']
    calls=0;copies=Counter();rows=[];duration=0.
    for i,part in enumerate(parts):
        old_path=item(root,'mpdev3',i)
        old=read(old_path)
        blob=read(item(root,key,i))
        assert blob['key']==part['key']==old['key'] and blob['parent']==digest(old_path)
        assert blob['qsha']==part['row']['qsha'] and old['qid']==part['row']['qid']
        assert len(blob['hashes'])==2 and all(len(t)==64 for t in blob['hashes'])
        levels=planner([old['weights'][:768],old['weights'][768:1536]])
        warm=blob['warm']
        assert [k for k,_ in warm]==(list(METHODS) if i==0 else [])
        assert len(blob['repetitions'])==4
        duration+=blob['seconds']
        cell={k:[] for k in METHODS}
        raw={k:[] for k in METHODS}
        z0=0
        for trial,order in zip(blob['repetitions'],permutations(i),strict=True):
            assert [x['name'] for x in trial]==order and set(order)==set(METHODS)
            for x in trial:
                k,p=x['reader'],x['preview']
                name=x['name']
                checks(name,k,p,x['route'],x['ids'],levels)
                if p:
                    u,v=x['scores']
                    assert all(math.isfinite(t) and t<=0 for t in (u,v))
                    assert x['route']==int(v>u) and x['preview_text']>0 and x['preview_text']%2==0
                else:
                    assert x['scores'] is None and x['preview_text']==0
                assert set(x['ns'])==set(a.CLOCK)
                ns=[x['ns'][k] for k in a.CLOCK]
                assert min(ns)>0 and all(type(v)==int for v in ns) and sum(ns)==x['total']
                z0+=x['total']
                assert x['peak']>=max(x['base'],x['end']) and x['base']>0
                assert x['reader_text']>0 and x['kv']==KV3*(x['reader_text']+k)
                assert len(x['output'])==4 and len(x['logits_sha'])==64
                raw[name].append(x)
                cell[name].append(dict(ns=ns,**{f:x[f] for f in
                     ('peak','base','kv','reader','preview','reader_text','preview_text')}))
                calls+=1
        assert z0*1.e-9<blob['seconds']
        assert len({x['reader_text'] for z in raw.values() for x in z})==1
        assert len({x['preview_text'] for z in raw.values() for x in z if x['preview']})==1
        for name,trace in raw.items():
            assert len(trace)==REPS
            for field in ('output','logits_sha','route','scores','ids'):
                copies[field]+=int(any(v[field]!=trace[0][field] for v in trace[1:]))
            if warm:copies['warm_output']+=int(dict(warm)[name]!=trace[0]['output'])
        for marker in 'SL':
            given=[v for n,trace in raw.items() if n.startswith(marker) for v in trace]
            copies['cross_width_score']+=int(any(v['scores']!=given[0]['scores'] for v in given[1:]))
            copies['cross_width_pick']+=int(any(v['route']!=given[0]['route'] for v in given[1:]))
        rows.append(dict(group=i,arms=[cell[k] for k in METHODS]))
    assert calls==len(rows)*9*4
    return dict(name=key,arms=list(METHODS),clock=list(a.CLOCK),groups=len(rows),rows=rows,copies=dict(copies)),dict(
        calls=calls,seconds=duration,copies=dict(copies),warmed=len(METHODS))


def marks(predictions,labels):
    vals=[grade(z['pred'],labels) for z in predictions]
    for r in predictions:
        assert math.isfinite(r['margin']) and r['margin']>=0
        assert 1<=r['generated']<=32 and (not r['capped'] or r['generated']==32)
    return dict(score=[v['anls'] for v in vals],exact=[v['correct'] for v in vals],
                cap=[int(z['capped']) for z in predictions],tie=[int(z['margin']==0) for z in predictions])


def actual(root,key):
    spec,parts=controls(root,key)
    assert not spec['timing']
    sm=spec['smoke']
    seed='mppsm3' if sm else 'mppeval3'
    jobs=spec['source']
    ids={name:i for i,name in enumerate(sorted(r['key'] for r in parts))}
    rows=[];total=0;calls=0;duration=0.;dense_drift=0
    for i,part in enumerate(parts):
        block=read(item(root,key,i))
        preview=read(item(root,jobs,i))
        orig=read(item(root,seed,i))
        assert block['key']==preview['key']==orig['key']==part['key']
        assert block['parent']==digest(item(root,jobs,i))
        assert preview['parent']==digest(item(root,seed,i))
        if not sm:
            rates=read(item(root,'kdeval3',i))
            assert rates['key']==block['key'] and rates['parent']==preview['parent']
            assert len(rates['galleries'])==len(part['galleries'])
        duration+=block['seconds']
        for j,(g,m,p,b) in enumerate(zip(part['galleries'],orig['galleries'],preview['galleries'],block['galleries'],strict=True)):
            assert g['pages']==m['pages'] and m['metadata']['visual']==p['visual']
            plans=planner(m['metadata']['weights'])
            if not sm:
                base=rates['galleries'][j]['levels']
                for r,s in zip(base,plans,strict=True):
                    assert r['k']==s['k'] and r['ids']==s['ids'] and len(r['answers'])==len(g['items'])
            for t,(q,anchor,choice,y) in enumerate(zip(g['items'],m['questions'],p['questions'],b['questions'],strict=True)):
                assert q['qid']==anchor['qid']==choice['qid']==y['qid']
                assert q['qsha']==anchor['question_sha']==choice['question_sha']==y['qsha']
                assert y['pack']==anchor['pack'] and y['reader_text']==y['pack']['full_len']-1536
                assert y['large']==choice['large']==anchor['signals']['ll'] and y['small']==choice['small']
                assert set(y['answers'])==set(METHODS)
                small,_=check(y['small'],96,sm)
                large,_=check(y['large'],192,sm)
                assert large==doc_choice(anchor)
                live=[];prior=[]
                for name in METHODS:
                    z=y['answers'][name]
                    k,price=procedure(name)
                    d={0:None,192:small,384:large}[price]
                    assert z['pick']==d
                    checks(name,k,price,d,z['ids'],plans)
                    assert 1<=len(z['tokens'])==z['generated']<=32
                    assert z['capped'] in (True,False) and (not z['capped'] or z['generated']==32)
                    assert math.isfinite(z['margin']) and z['margin']>=0
                    live.append(z)
                    if name=='dense':
                        dense_drift+=int(z['pred']!=anchor['dense']['pred'])
                        prior.append(anchor['dense'])
                    elif not sm:
                        measurements=base[k//192-1]['answers'][t]
                        assert measurements['key']==q['qid'] and measurements['user_sha']==anchor['user_sha']
                        s=schedule(768,k)['lookup']['native'][d if price else 0]
                        prior.append(measurements['outputs'][s['O' if price else 'B']])
                    calls+=1
                total+=1
                if not sm:
                    same=[int(v['pred']==w['pred']) for v,w in zip(live,prior,strict=True)]
                    rows.append(dict(group=ids[part['key']],same=same,
                                     live=marks(live,q['labels']),prior=marks(prior,q['labels'])))
    assert total==spec['questions'] and calls==9*total
    assert len(rows)==(0 if sm else 834)
    rows.sort(key=lambda r:r['group'])
    return dict(name=key,arms=list(METHODS),groups=len(parts),rows=rows),dict(
        calls=calls,questions=total,seconds=duration,dense_drift=dense_drift,previews_repeated=total*2)


def generate(root,key):
    if key in ('ptsm3','ptdev3'):return timing(root,key)
    if key in ('pasm3','paeval3'):return actual(root,key)
    raise KeyError(key)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=['ptsm3','ptdev3','pasm3','paeval3'])
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    for key in args.keys:
        out,summary=generate(args.work,key)
        if 'sm' not in key:
            dst=args.work/'graded'/'execution'/(key+'.json.gz')
            store_grade(out,dst)
            assert a.read(dst)==out
        print(key,summary)
