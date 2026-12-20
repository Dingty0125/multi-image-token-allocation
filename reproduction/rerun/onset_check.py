"""Validate the matched onset study, then score both directions without revealing text."""
from hashlib import sha256
from pathlib import Path
from math import isfinite, log
import argparse
import json
import os
import re
import numpy as np

from analysis import onset as a
from .score import (read, item, inventory, check_modules, checked, plan, digest, score,
                    amount, store_grade)
from .tail_check import histories, references, older, recipe
from .tail_controls import d, DEPTH, result
from .acc_check import validate_delta
import onset_spec as spec

KEYS = ('oism3','oitrain3')


def specification(root,key):
    if key not in KEYS:
        raise ValueError(key)
    check_modules()
    for task in plan([key]):
        checked(task,root)
    smoke = key == 'oism3'
    source, prior = 'rk'+key[2:], 'sky'+key[2:]
    s,p,h = [read(root/k/'spec.json') for k in (key,source,prior)]
    split = 'dev' if smoke else 'train'
    tasks,stats,index = inventory(root,'cord',split)
    if smoke:
        tasks = tasks[:1]
    else:
        references(root)
        assert stats == dict(selected=186, distinct=184)
        used = {r['uid'] for _,records in tasks for r in records}
        assert len(used) == 372
        for tag in ('dev','eval'):
            assert used.isdisjoint(r['uid'] for _,pair in inventory(root,'cord',tag)[0] for r in pair)
    for z in (s,p,h):
        assert z['blocks'] == len(tasks) == (1 if smoke else a.BLOCKS)
        assert z['index']==index and z['stats']==stats and z['backend']=='math'
        assert z['model']=='3b' and z['split']==split and z['dataset']=='cord'
        assert z['smoke']==smoke and z['versions']==p['versions']
    assert s['revisions']==p['revisions']
    assert s['settings']==spec.configuration() and s['eos']==h['eos']
    assert s['source']==h['source']==s['retriever']==h['retriever']==source
    assert s['parents']==h['parents']=={source:digest(root/source/'spec.json')}
    assert h['settings']==[recipe(k) for k in (96,384)]
    assert p['settings']==[older(384,k) for k in (96,192,288,384)]
    assert p['sources'].items()<=s['sources'].items()
    extra = ('bundle_design','cord_probe','design','menu_score','mp_design','mp_run','mp_vision',
             'neighbor_reader','polar_run3','tail_design','tail_reader','tail_checks','tail_run',
             'accum_run','operand_diagnostic','split_reference','onset_spec','onset_run',
             'onset_grid','onset_reference')
    assert set(s['sources'])==set(p['sources'])|{v+'.py' for v in extra}
    assert len(s['settings'])==6 and s['source']==source
    assert s['initial'] is True and s['reader_reduced'] is s['tf32'] is False
    assert s['treatment']=='onset' and s['cap']==24 and s['questions']==len(tasks)*8
    return tasks,s,p,h


def sha(x):
    return sha256(x.tobytes(order='C')).hexdigest()


def hashes(items):
    for h in items:
        assert re.fullmatch('[a-f0-9]{64}',h)


def reference_bias(setting,stage):
    # Build the two image runs directly, without calling the decoder recipe.
    k,t,side = (setting[n] for n in ('k','total','slot'))
    x = np.zeros((16,k+18),dtype='<f4')
    for j,row in enumerate(setting["rows"]):
        n = (k//2,7*k//8)[(j//2)%2]
        m = (t//2,7*t//8)[j%2]
        left,right = (n,k-n)[::1-2*side]
        first,last = (m,t-m)[::1-2*side]
        assert row["counts"]==[left,right] and row["suffix"]==[j,first,last]
        if stage=="prefix" and j%8<4:
            assert row["prefix"]==[j,left,right]
            continue
        assert row[stage]==[j,first,last]
        x[j,15:15+left]=log(first/left)
        x[j,17+left:17+k]=log(last/right)
    return x


def steps(batch):
    return max(z["generated"] for z in batch["answers"])


def measured(z,setting,plans,prompts,s):
    k,t,side = (setting[n] for n in ('k','total','slot'))
    fields = spec.check_layout(plans[int(k==384)][side],setting)
    assert z['plan']==d.digest(fields)
    assert z['layout']['counts']==[0]*8+[3*k//8]*8
    hashes(z['layout'][k] for k in ('pos','changed_sha'))
    assert z['offsets']=={q:sha(reference_bias(setting,q)) for q in ('prefix','suffix')}
    twins = [(j,j+4) for j in (0,3,8,11)] if k==t else []
    assert z['twins']==4+len(twins) and z['layers']==DEPTH['3b']==36
    assert len(z["anchors"])==len(z["outputs"])==len(prompts)==4
    for digest_pair,output,(_,seq) in zip(z['anchors'],z['outputs'],prompts,strict=True):
        assert len(digest_pair)==2
        hashes(digest_pair)
        result(output,[r['counts'] for r in setting['rows']],k,seq,s)
        for l,r in twins:
            assert output['answers'][l]==output['answers'][r]
        if twins:
            assert digest_pair[0]==digest_pair[1]
    return 1+sum(steps(out) for out in z["outputs"])


def same_slot(left,right):
    assert left['anchors']==right['anchors']
    for x,y in zip(left['outputs'],right['outputs'],strict=True):
        for i in (0,4):
            assert x['answers'][i]==y['answers'][i]


def mask_sha(setting,count,columns):
    cut = 18+setting["k"]
    weights = reference_bias(setting,"suffix")
    padded = np.pad(weights,((0,0),(0,columns-cut)))
    starts = np.array([cut if i%8<4 else 15 for i in range(16)])
    q = np.arange(columns-count,columns)
    m = padded[:,None,:]*(q[None,:]>=starts[:,None])[:,:,None]
    m[:,np.arange(columns)[None,:]>q[:,None]] = -np.inf
    return sha(m)


def reference(z,grid,setting,seq):
    output = grid['outputs'][0]
    assert z['matched']==z['repeated_tensors']==72 and z['repeated_logits']==z['logits']
    for f in ('tokens','gaps'):
        assert z[f]==[a[f] for a in output['answers']]
    assert z['repeated_rows']==16
    hashes([z['direct'],z['logits']])
    assert len(z['records'])==16
    for record in z['records']:
        validate_delta(record)
        assert record['cos']>.99
    k=setting['k']
    length,cut = seq-768+k, k+18
    calls=[(length,length),(cut,cut),(length-cut,length)]
    calls.extend((1,length+j) for j in range(1,steps(output)))
    assert len(z['calls'])==len(calls)==2+steps(output)
    for i,(state,(count,total)) in enumerate(zip(z['calls'],calls,strict=True)):
        assert state['queries']==count and state['columns']==total
        assert state['mask']==mask_sha(setting,count,total)
        hashes([state['positions']])
        if i==1:
            assert state['positions']==grid['layout']['pos']
    return len(calls)+1+steps(output)


def grade(group,display,j,slot,pair,grids):
    target = (j//2)^(j%2)
    values = {k:[] for k in a.FIELDS}
    for g in grids:
        for entry in g['outputs'][j]['answers']:
            marked=score("cord",entry["pred"],pair[target])
            row=(marked['correct'],marked['strict'],int(entry['capped']),int(entry['margin']==0),
                 int(0 in entry['gaps']),entry['generated'])
            for name,v in zip(a.FIELDS,row,strict=True):
                values[name].append(v)
    assert all(len(v)==96 for v in values.values())
    return dict(group=group,display=display,prompt=j,slot=slot,annotated=target^display,
                same_total=len({amount(p['totals'][0]) for p in pair})==1, **values)


def recover(root,key):
    tasks,s,prev,old = specification(root,key)
    ids={name:i for i,name in enumerate(sorted(uid for uid,_ in tasks))}
    assert len(ids)==len(tasks)
    meta,examples,stats=[],[],[]
    for ix,(uid,pair) in enumerate(tasks):
        info,checks=histories(root,'tail'+key[2:],ix,pair,uid,s,prev,old)
        path=item(root,key,ix)
        z=read(path)
        assert z['key']==uid and all(z[k]==v for k,v in info.items())
        log_file=path.with_suffix('.log')
        assert digest(log_file)==z['log']
        events=[json.loads(line) for line in log_file.read_text().splitlines()]
        log=iter(events)
        assert next(log)==dict(phase='begin',reduced=True)
        assert next(log)==dict(phase='prepared',**info)
        assert next(log)==dict(phase='guarded',reduced=False)
        assert len(z['records'])==len(checks)==2 and len(z['controls'])==(2 if s['smoke'] else 0)
        calls=0
        for f,(plans,prompts,levels,repeated) in enumerate(checks):
            assert next(log)==dict(phase='start_display',flip=f)
            frames=z['records'][f]
            for grid,(item0,config) in enumerate(zip(frames,s['settings'],strict=True)):
                assert next(log)==dict(phase='grid',index=grid,validation=False)
                assert [next(log) for _ in range(4)]==[dict(phase='prompt', index=j) for j in range(4)]
                calls+=measured(item0,config,plans,prompts,s)
                assert next(log)==dict(phase='saved',index=grid,digest=d.digest(item0))
                if grid%2:
                    same_slot(frames[grid-1],item0)
            for side in (0,1):
                assert frames[side]['layout']==frames[side+2]['layout']
            for j,(slot,_) in enumerate(prompts):
                examples.append(grade(ids[uid],f,j,slot,pair,frames))
        for f,controls in enumerate(z['controls']):
            assert next(log)==dict(phase='start_checks',flip=f)
            seq=checks[f][1][0][1]
            for grid,(control,config) in enumerate(zip(controls,s['settings'],strict=True)):
                assert next(log)==dict(phase='grid',index=grid,validation=True)
                assert next(log)==dict(phase='prompt',index=0)
                assert next(log)==dict(phase='first',k=config['k'],total=config['total'],
                                       slot=config['slot'],checks=control['records'])
                calls+=reference(control,z['records'][f][grid],config,seq)
                stats.extend(control['records'])
                assert next(log)==dict(phase='checked',index=grid,digest=d.digest(control))
        assert next(log)==dict(phase='restored',reduced=True,calls=calls)
        assert next(log)==dict(phase='end',peak_MB=z['peak_MB']) and not list(log)
        assert len(events)==(129 if s['smoke'] else 79)
        assert calls==z['forwards'] and 0<z['peak_MB']<23000
        assert all(isfinite(z[k]) and z[k]>0 for k in ('encode','normal','setup'))
        assert z['encode']<z['normal'] and isfinite(z['extra']) and z['extra']>=0
        assert (z['extra']>0)==s['smoke']
        fields={k:z[k] for k in ('setup','normal','extra','encode','peak_MB','forwards')}
        meta.append(dict(**fields,sha=digest(path),events=len(events)))
    examples.sort(key=lambda x:x['group'])
    assert len(examples)==s['questions'] and len(stats)==(192 if s['smoke'] else 0)
    if not s['smoke']:
        assert sum(q['slot']!=q['annotated'] for q in examples)==16
        assert sum(q['same_total'] for q in examples)==16
    return dict(name=key,groups=s['blocks'],columns=a.names(),examples=examples),meta,stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    records,rows,checks=recover(args.work,args.key)
    print(len(rows),'pairs',len(records['examples']),'requests',len(checks),'development checks')
    if args.key==KEYS[1]:
        dest=args.work/'graded'/'receipts'/(args.key+'.json.gz')
        store_grade(records,dest)
        if args.require_identical:
            assert records==a.load(a.DATA/dest.name)
