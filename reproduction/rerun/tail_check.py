"""Reconstruct the intervention and both comparison panels using original receipt files."""
from pathlib import Path
from hashlib import sha256
import argparse
import json,os,gzip,math
from .score import (request,request_choice,score,amount,inventory,digest,read,item,plan,
                    checked,store_grade,check_modules,HERE)
from .receipt_rates import references
from .strength import validate_level
from .tail_controls import counts,physical,verify_meta,result,schedule,controls,d
from strength_design import recipe
from fraction_design import schedule as older

KEYS=('tailsm3','tailsm7','tailtrain3','tailtrain7')
BEFORE=('U0','U1','V0','V1')
ARMS='BMCO'
FIELDS=('score','literal','cap','first','tie','length','text','amount','tokens','margin','gaps')
DATA=HERE.parent/'data'/'receipts'


def specification(root,key):
    if key not in KEYS:raise ValueError(key)
    check_modules()
    for task in plan([key]):checked(task,root)
    smoke='sm' in key
    model=key[-1]+'b'
    source='rk'+key[4:]
    detector=source[:-1]+'3'
    expanded='sky'+key[4:]
    split='dev' if smoke else 'train'
    tasks,stats,index=inventory(root,'cord',split)
    if smoke:tasks=tasks[:1]
    else:
        references(root)
        assert stats==dict(selected=186,distinct=184)
        used={r['uid'] for _,p in tasks for r in p}
        assert len(used)==372
        for where in ('dev','eval'):
            assert used.isdisjoint(r['uid'] for _,p in inventory(root,'cord',where)[0] for r in p)
    s,prev,old=[read(root/n/'spec.json') for n in (key,source,expanded)]
    assert len(tasks)==s['blocks']==prev['blocks']==old['blocks']==(1 if smoke else 186)
    assert s['settings']==[schedule(k) for k in (96,384)]
    assert s['backend']==prev['backend']==old['backend']=='math'
    assert s['revisions']==prev['revisions']
    assert s['index']==prev['index']==old['index']==index and s['stats']==prev['stats']==old['stats']==stats
    assert s['versions']==prev['versions']==old['versions']
    assert s['eos']==old['eos'] and s['model']==prev['model']==old['model']==model
    assert s['source']==old['source']==source and s['retriever']==old['retriever']==detector
    assert s['parents']==old['parents']=={n:digest(root/n/'spec.json') for n in (source,detector)}
    assert old['settings']==[recipe(k) for k in d.WIDTHS]
    assert prev['settings']==[older(384,k) for k in (96,192,288,384)]
    assert prev['sources'].items()<=s['sources'].items()
    required={'bundle_design','cord_probe','design','menu_score','mp_design','mp_run','mp_vision',
              'neighbor_reader','polar_run3','tail_design','tail_reader','tail_checks','tail_run'}
    assert set(s['sources'])==set(prev['sources'])|{m+'.py' for m in required}
    return tasks,s,prev,old


def histories(root,key,i,pair,uid,s,prev,old):
    src,det,rep=s['source'],s['retriever'],'sky'+key[4:]
    a,h,b=[read(item(root,n,i)) for n in (src,det,rep)]
    assert uid==a['key']==h['key']==b['key']
    refs={n:digest(item(root,n,i)) for n in (src,det)}
    assert b['parents']==refs and a['detector']==(None if src==det else refs[det])
    assert a['uids']==h['uids']==b['uids']==[p['uid'] for p in pair]
    assert a['value']==b['value'] and h['detector'] is None
    assert len(a['galleries'])==len(h['orders'])==len(b['galleries'])==2
    controls=[]
    for f,step in enumerate((1,-1)):
        weights=a['weights'][::step]
        levels=a['galleries'][f]['levels']
        repeated=b['galleries'][f]['levels']
        assert len(levels)==4 and len(repeated)==2
        order=h['orders'][f]
        assert order['flip']==f and len(order['signals'])==2
        plans=[]
        for m,l in enumerate((0,3)):
            k=d.WIDTHS[m]
            groups=[physical(weights,k,u) for u in d.MODES]
            for j,p in enumerate(groups):
                assert p['physical'][0]['keep']==levels[l]['ids'][0]
                assert p['physical'][1]['keep']==levels[l]['ids'][j+1]
            plans.append(groups)
            validate_level(repeated[m],levels[l],weights,old['settings'][m],old)
        queries=[]
        for j in range(4):
            text=request('cord',pair,*divmod(j,2))
            slot=request_choice(text,order['signals'])
            left=order['prompts'][j]
            assert left['user']==a['orders'][f]['prompts'][j]['user']
            token=sha256(str(left['user']).encode('ascii')).hexdigest()
            prompt=sha256(text.encode()).hexdigest()
            assert left['prompt_sha']==prompt
            for level in levels+repeated:
                call=level['answers'][j]
                assert call['key']==j and call['user_sha']==token and call['prompt_sha']==prompt
                assert call['pack']==a['orders'][f]['prompts'][j]['pack'] and call['pack']['start']==15
            queries.append((slot,call['pack']['full_len']))
        controls.append((plans,queries,levels,repeated))
    info=dict(parents=refs,encoding=d.digest({k:a[k] for k in ('uids','weights','value','orders')}),
              display_inputs=d.digest(h['orders']))
    return info,controls


def canonical(width,slot,name):
    return f"{width}.{0 if name=='U0' else slot}.{name}"


def flatten(y,k):
    out={}
    for s in d.MODES:
        for t,v in zip(d.full(s),y[s]['answers'],strict=True):
            label=canonical(k,s,t['name'])
            assert out.setdefault(label,v)==v
    for t,v in zip(d.compact(),y[2]['answers'],strict=True):
        label=canonical(k,t['d'],t['name'])
        assert label not in out
        out[label]=v
    assert len(out)==67
    return out


def comparison(before,expanded,j):
    original={}
    repeat={}
    for m,t in enumerate((0,3)):
        k=d.WIDTHS[m]
        a=older(384,k)['lookup']['fixed']
        b=recipe(k)['lookup'][('f1','n4')[m]][2]  # 14 out of 16
        for p,z,out in ((a,before[t],original),(b,expanded[m],repeat)):
            y=z['answers'][j]['outputs']
            for s in d.MODES:
                for tag,arm in zip(BEFORE,ARMS,strict=True):
                    key=canonical(k,s,tag)
                    assert out.setdefault(key,y[p[s][arm]])==y[p[s][arm]]
    assert len(original)==len(repeat)==14 and list(original)==list(repeat)
    return original,repeat


def anonymize(group,display,j,slot,pair,observed,first,second):
    """Local classes allow comparing outputs within one request. Never write an answer or a token id."""
    target=(j//2)^(j%2)
    classes=[{} for _ in range(5)]
    def encode(a):
        g=score('cord',a['pred'],pair[target])
        seq=None if 'tokens' not in a else tuple(a['tokens'])
        gaps=None if 'gaps' not in a else tuple(a['gaps'])
        fields=(a['pred'],amount(a['pred']),seq,a['margin'],gaps)
        encoded=[-1 if x is None else table.setdefault(x,len(table)) for table,x in zip(classes,fields,strict=True)]
        return [g['correct'],g['strict'],int(a['capped']),int(a['margin']==0),
                -1 if gaps is None else int(0 in gaps),a['generated'],*encoded]
    rows=[encode(a) for group0 in (observed,first,second) for a in group0.values()]
    assert len(rows)==162
    return dict(group=group,display=display,prompt=j,slot=slot,annotated=target^display,
                same_total=len({amount(p['totals'][0]) for p in pair})==1,
                values=[list(x) for x in zip(*rows,strict=True)])


def recover(root,key):
    tasks,s,prev,old=specification(root,key)
    ids={name:i for i,name in enumerate(sorted(uid for uid,_ in tasks))}
    assert len(ids)==len(tasks)
    meta=[]
    examples=[]
    stats={}
    columns=None
    for i,(uid,pair) in enumerate(tasks):
        info,checks=histories(root,key,i,pair,uid,s,prev,old)
        path=item(root,key,i)
        z=read(path)
        assert z['key']==uid and all(z[k]==v for k,v in info.items())
        log_file=path.with_suffix('.log')
        assert digest(log_file)==z['log']
        events=[json.loads(line) for line in log_file.read_text().splitlines()]
        log=iter(events)
        assert next(log)==dict(phase='begin') and next(log)==dict(phase='ready',**info)
        assert len(z['frames'])==2 and len(z['controls'])==(2 if s['smoke'] else 0)
        for f,(plans,prompts,levels,repeated) in enumerate(checks):
            seen=[{} for _ in range(4)]
            for m,(k,v) in enumerate(zip(d.WIDTHS,z['frames'][f],strict=True)):
                assert next(log)==dict(phase='grid',flip=f,k=k)
                assert v['k']==k and len(v['answers'])==4
                verify_meta(v['meta'],plans[m],k,s['model'])
                for j,(row,(_,seq)) in enumerate(zip(v['answers'],prompts,strict=True)):
                    for a,(batch,active,width) in enumerate(zip(row,counts(k),[k,k,5*k//8],strict=True)):
                        assert next(log)==dict(phase='before',j=j,batch=a)
                        assert next(log)==dict(phase='after',j=j,batch=a,output=batch)
                        result(batch,active,width,seq,s)
                    seen[j].update(flatten(row,k))
                assert next(log)==dict(phase='sealed',sha=d.digest(v))
            for j,(slot,_) in enumerate(prompts):
                initial,repeat=comparison(levels,repeated,j)
                header=list(seen[j])+['I.'+k for k in initial]+['II.'+k for k in repeat]
                if columns is None:columns=header
                assert columns==header and len(set(header))==162
                examples.append(anonymize(ids[uid],f,j,slot,pair,seen[j],initial,repeat))
        if s['smoke']:
            for f,items in enumerate(z['controls']):
                for m,(k,t) in enumerate(zip(d.WIDTHS,items,strict=True)):
                    assert next(log)==dict(phase='control',flip=f,k=k)
                    controls(t,z['frames'][f][m],log,s,pair[0],checks[f][1][0][1],f==0,stats)
                    assert next(log)==dict(phase='certified',sha=d.digest(t))
        assert next(log)==dict(phase='end') and not list(log)
        assert len(events)==(287 if s['smoke'] else 107)
        assert all(math.isfinite(v) and v>0 for v in [z['encode'],z['normal'],z['setup'],*z['grids']])
        assert z['seconds']==z['normal']+z['extra'] and sum(z['grids'])+z['encode']<=z['normal']
        assert 0<z['primary_MB']<=z['peak_MB'] and len(z['grids'])==4
        assert (z['extra']>0)==s['smoke'] and (s['smoke'] or z['extra']==0)
        one={k:z[k] for k in ('setup','encode','grids','normal','extra','primary_MB','peak_MB')}
        meta.append(dict(**one,sha=digest(path),events=len(events)))
    examples.sort(key=lambda x:x['group'])
    assert len(examples)==s['questions']
    if s['smoke']:assert {k:len(v) for k,v in stats.items()}==dict(math=72,default=72,single=136)
    else:
        assert sum(q['slot']!=q['annotated'] for q in examples)==16
        assert sum(q['same_total'] for q in examples)==16 and not stats
    return (dict(name=key,groups=s['blocks'],columns=columns,fields=list(FIELDS),examples=examples),meta,stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    records,rows,numerical=recover(args.work,args.key)
    print(len(rows),'pairs',len(records['examples']),'requests',{n:len(v) for n,v in numerical.items()})
    if 'sm' not in args.key:
        dest=args.work/'graded'/'receipts'/(args.key+'.json.gz')
        store_grade(records,dest)
        if args.require_identical:assert records==json.loads(gzip.decompress((DATA/dest.name).read_bytes()))
