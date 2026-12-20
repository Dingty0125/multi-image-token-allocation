"""Recover both complete integer grids. Reject incomplete or ambiguous executions."""
from collections import Counter,defaultdict
from pathlib import Path
from math import isfinite,ceil
from statistics import fmean
import argparse
import json
from .dense_history import histories,selection_check,Classes,study,design,verify_token
from .score import read,digest,store_grade,score
from .inputs import check_modules,HERE


def rules(k,d,actions):
    # Independent reconstruction in absolute image order.
    assert len(actions) in (1,9)
    first=[]
    suffix=[]
    for r,s in actions:
        q=(r,k-r)[d]
        a=(s,384-s)[d]
        ix=first.index(q) if q in first else len(first)
        if ix==len(first):first.append(q)
        suffix.append([ix,a,384-a])
    n=len(first)
    first.extend([k//2]*(len(actions)-n))
    return first,suffix,n


def sequence(k,label,dev):
    b=[k//2,192]
    if dev:
        c=[b,[k//2,0],[k//2,1],[k//2,217],[k//2,384],[1,192],[k-1,192],[k*7//8,336],[k//8,48]]
        v=[b]+[[r,192] for r in [1,k//8,k//4,3*k//8,5*k//8,3*k//4,7*k//8,k-1]]
        if label=='nine':return [c,v]
        return [[x] for x in c+[[k//2,336],[k*7//8,192],b]]
    m,c,o=study.axes(k)
    other=[list(x) for x in m+c+o if list(x)!=b]
    if label=='singleton':return [[b]]+[[x] for x in other]
    assert label=='nine'
    return [[b,*other[i:i+8]] for i in range(0,len(other),8)]


def verify_output(y,active,k,seq,eos):
    steps=max(a['generated'] for a in y['answers'])
    assert len(active)==len(y['answers']) and len(active) in (1,9)
    for a in y['answers']:verify_token(a,eos)
    assert y['check']==dict(active=active,steps=steps,hooks=36*steps,cut=k+18,seq=seq,
                            layers=36,verified=72)
    assert y['checked']==36*(1+steps)
    assert y['kv']==36864*(k+18)*len(active)


def native(direct,selected,label):
    a,b=[score('cord',x['pred'],label) for x in (direct,selected)]
    return dict(text=int(direct['pred']!=selected['pred']),length=int(direct['generated']!=selected['generated']),
                termination=int(direct['capped']!=selected['capped']),margin=int(direct['margin']!=selected['margin']),
                amount=a['correct']-b['correct'],literal=a['strict']-b['strict'])


def verify_series(block,series,order,h,eos,dev):
    k=series['k']
    mode=series['layout']
    d=block['slot']
    seq=block['pack']['full_len']-768+k
    expected=sequence(k,mode,dev)
    direct=[]
    timings=[]
    counter=Counter()
    out={}
    firsts=Counter()
    for row,actions in zip(series['batches'],expected,strict=True):
        assert row['actions']==actions
        first,recipe,distinct=rules(k,d,actions)
        assert first==row['first'] and recipe==row['recipe'] and distinct==row['distinct']
        firsts.update(first)
        assert all(0<q<k for q in first)
        ids=[sorted(order[0][:q]+order[1][:k-q]) for q in first]
        assert row['support']==design.digest(ids)
        for m,(i,a,b) in zip(actions,recipe,strict=True):
            assert (first[i],k-first[i])[d]==m[0] and (a,b)[d]==m[1] and a+b==384
            if mode=='nine' and m[0]==k//2:assert i==0
        active=[[first[j],k-first[j]] for j,_,_ in recipe]
        verify_output(row['output'],active,k,seq,eos)
        t=row['seconds']
        assert isfinite(t) and t>0
        timings.append(t)
        ys=row['output']['answers']
        for m,y in zip(actions,ys,strict=True):
            assert out.setdefault(tuple(m),y)==y
            counter[tuple(m)]+=1
        trial=row['development']
        if not dev:
            assert not trial
            continue
        back=trial['reversed']
        assert back['answers']==ys[::-1]
        verify_output(back,active[::-1],k,seq,eos)
        ix=[j for j,(i,a,b) in enumerate(recipe) if first[i]==a and k-first[i]==b]
        if ix:
            assert ix==trial['native']
            for j,x,cos,top,gap in zip(ix,trial['direct'],trial['cos'],trial['top'],trial['max_abs'],strict=True):
                assert .99<cos<=1.00001 and isfinite(gap) and gap>=0 and type(top) is bool
                assert (1<=x['generated']<=24 and (not x['capped'] or x['generated']==24)
                        and isfinite(x['margin']) and x['margin']>=0)
                direct.append(dict(cos=cos,max_abs=gap,top=top,**native(x,ys[j],h['pair'][1])))
        else:assert set(trial)=={'reversed'}
    assert series['repeated']=={str(n):c for n,c in firsts.items() if c>1}
    assert counter==Counter(tuple(q) for z in expected for q in z)
    if not dev:
        b=(k//2,192)
        assert counter.pop(b)==(1 if mode=='singleton' else (60 if k==96 else 96))
        assert all(v==1 for v in counter.values())
        assert len(out)==(481 if k==96 else 769)
        assert list(out)==design.choices(k)
    return out,timings,direct


def formula(timing,setup,charged):
    assert len(timing)==8 and charged>0 and 0<setup<charged
    worst={layout:max(fmean(times) for (f,tag,k),times in timing.items() if tag==layout)
           for layout in study.LAYOUTS}
    estimate=ceil(2*(1250*worst['singleton']+156*worst['nine'])+max(120,setup)+60)
    return dict(means={f'{f}.{tag}.{k}':fmean(times) for (f,tag,k),times in timing.items()},
                maxima=worst,setup=setup,charged=charged,projection=estimate,
                left=2400-charged,eligible=(charged<=300 and estimate<=2400-charged))


def admission(meta,timing,elapsed):
    """Charge the complete process wall clock. Reserve one second for the timeout."""
    assert isfinite(elapsed) and elapsed>=meta['seconds']>meta['setup']>0
    charged=ceil(elapsed)
    gate=formula(timing,meta['setup']+charged-meta['seconds'],charged)
    gate['launchable']=gate['eligible'] and gate['projection']<=gate['left']-1
    return gate


def prior_controls(h):
    rows=[]
    for f in (0,1):
        for i,k in enumerate(study.WIDTHS):
            lev=h['new']['galleries'][f]['levels'][i]
            for j,q in enumerate(lev['answers']):
                a=q['anchors']
                for ix,x,cos,top in zip(h['t']['settings'][i]['anchors'],a['direct'],a['cos'],a['top'],strict=True):
                    assert .99<cos<=1.00001
                    label=h['pair'][(j//2)^(j%2)]
                    rows.append(dict(cos=cos,top=top,**native(x,q['outputs'][ix],label)))
    assert len(rows)==144
    return rows


def verify_run(root,smoke):
    if not __debug__:raise RuntimeError('enable assertions')
    check_modules()
    h=histories(root,smoke)
    if not smoke:selection_check(h)
    key='dlsm3' if smoke else 'dlcase3'
    path=root/key
    assert {p.name for p in path.iterdir()}=={'spec.json','0000.json'}
    x=read(path/'0000.json')
    s=read(path/'spec.json')
    assert s['smoke']==smoke and s['answer_informed'] and s['model']=='3b' and s['blocks']==1
    assert (s['treatment'],s['split'],s['backend'],s['cap'])==('dense',h['s']['split'],'math',24)
    assert s['parent_files']==h['parent_files'] and s['parents']==h['parents']
    assert s['versions']==h['s']['versions'] and s['revisions']==h['s']['revisions']
    assert s['index']==h['index'] and s['stats']==h['stats'] and s['dataset']=='cord'
    assert s['eos']==h['t']['eos'] and s['prompt']==1 and s['block']==(0 if smoke else 174)
    assert s['rank']==(0 if smoke else 157) and s['orientations']==([0,1] if smoke else [0])
    assert s['questions']==len(x['frames'])==len(s['orientations'])
    extra={n:digest(HERE/'programs'/n) for n in design.EXTRA}
    assert s['sources']=={**h['t']['sources'],**extra} and x['key']==h['key']
    assert s['manifest_sha']==design.digest(s['manifest'])==design.digest(design.plan(smoke))
    assert [(z['layout'],z['k']) for z in s['manifest']]==[(q,k) for q in study.LAYOUTS for k in study.WIDTHS]
    assert 0<x['setup']<x['seconds'] and 0<x['peak_MB']<25000
    times={}
    direct=[]
    n=0
    archive={}
    if not smoke:
        classes=Classes(h)
        archive=classes.historical()
        archive.update({k:{} for k in study.LAYOUTS})
    for old,block in zip(h['frames'],x['frames'],strict=True):
        assert old=={k:v for k,v in block.items() if k!='measurements'}
        f=old['orient']
        weights=h['old']['weights'][::1-2*f]
        order=[sorted(range(i*384,(i+1)*384),key=lambda q:(-w[q%384],q)) for i,w in enumerate(weights)]
        for key0,series in zip(s['manifest'],block['measurements'],strict=True):
            mode,k=series['layout'],series['k']
            assert key0==dict(layout=mode,k=k,batches=sequence(k,mode,smoke))
            raw,t,plain=verify_series(block,series,order,h,s['eos'],smoke)
            times[f,mode,k]=t
            direct.extend(plain)
            n+=sum(len(r['actions']) for r in series['batches'])
            if not smoke:
                archive[mode][str(k)]=[classes.row(*point,a) for point,a in raw.items()]
    assert n==(120 if smoke else 2654)
    assert x['setup']+sum(map(sum,times.values()))<=x['seconds']+.001
    meta=dict(key=key,blocks=1,questions=s['questions'],outputs=n,setup=x['setup'],seconds=x['seconds'],
              peak_MB=x['peak_MB'],manifest=s['manifest_sha'])
    if smoke:
        assert direct and all(q['cos']>.99 for q in direct)
        meta.update(native=direct,history=prior_controls(h))
        return meta,times,None
    receipt=dict(columns=list(study.COLS),slot=1,ordinal=1257,group=157,same_total=False,runs=archive)
    study.analyze(receipt)
    return meta,times,receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key',choices=['dlsm3','dlcase3'])
    parser.add_argument('--work',type=Path,default=Path('work'))
    parser.add_argument('--seconds',type=float,help='measured development wall time including startup')
    arg=parser.parse_args()
    check,timing,anon=verify_run(arg.work,arg.key=='dlsm3')
    if anon is not None:
        store_grade(anon,arg.work/'graded'/'receipts'/study.DATA.name)
    elif arg.seconds is not None:
        check['admission']=admission(check,timing,arg.seconds)
    print(json.dumps(check,indent=2,allow_nan=False))
