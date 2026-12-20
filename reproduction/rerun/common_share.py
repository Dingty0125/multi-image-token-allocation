"""Recover and regrade both visual-share assignments without GPU or model access."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import fmean
import argparse
import json
import math
import os

from .score import (plan,checked,read,item,digest,inventory,amount,store_grade,request,
                    request_choice,score)
from analysis import common_share as a
from fraction_design import planner,schedule
from visual_function_design import layout,report_keys


def check_settings(spec):
    assert spec['settings']==layout(384)
    assert spec['dataset']=='cord' and spec['n']==384 and spec['cap']==24
    assert spec['backend']=='math' and spec['eos']
    assert spec['questions']==8*spec['blocks']
    cfg=spec['settings']
    assert report_keys()==a.actions()
    for i,r in enumerate(cfg['rows']):
        name=r['name']
        donor=name.startswith('R')
        control=donor or name.startswith('I')
        k=96 if name[-1 if control else 0]=='L' else 384
        arm='B' if control else name[1]
        d=0 if arm=='B' else int(name[2])
        assert r['k']==k and r['mask']==(1+d if arm in 'CO' else 0)
        assert r['m']==([336,48] if arm in 'MO' else [192,192])[::1-2*d]
        assert r['arm']==arm
        expected=name[1:] if donor else name
        origin='R'+name if not donor and ('_' in name or name.startswith('I')) else name
        assert cfg['feed'][i]==cfg['ids'][expected] and cfg['source'][i]==cfg['ids'][origin]


def verify_audit(spec,record,run_counts):
    outputs=record['outputs']
    assert set(outputs)==set(a.actions())
    for tag in ('L','H'):assert outputs[tag+'B']==outputs['I'+tag]
    audit=record['audit']
    s=spec['settings']
    assert not audit['permuted'] and audit['dummy']==0.
    depth={'3b':36,'7b':28}[spec['model']]
    assert audit['depth']==depth and audit['cut']==402
    assert audit['seq']==record['pack']['full_len']-384
    assert audit['steps_taken']==max(o['generated'] for o in outputs.values())
    assert audit['verified']==6*depth and audit['calls']==depth*audit['steps_taken']
    assert audit['identity_checks']==sum(outputs[k+'B']['generated'] for k in 'LH')
    assert len(audit['prefill_check'])==len(audit['decode_check'])==depth
    err=[max(z) for z in zip(*(audit['prefill_check']+audit['decode_check']),strict=True)]
    assert err==audit['max_error'] and len(err)==7
    assert all(math.isfinite(v) and v>=0 for v in err)
    assert max(err[:3])<5e-6 and err[3]==0 and max(err[4:6])<5e-5
    for j,v in enumerate(err):run_counts['max_'+str(j)]=max(run_counts['max_'+str(j)],v)
    if spec['smoke']:
        values=audit['reference64']
        assert len(values)==3 and values[0]<5e-6 and values[2]<5e-5
    else:assert not audit['reference64']
    assert len(audit['donor_tokens'])==18
    assert len(audit['steps'])==len(audit['last'])==len(audit['prefill'])==len(audit['decision_mean'])==50
    for i,r in enumerate(s['rows']):
        name=r['name']
        expected=outputs[r['feed']]
        assert audit['steps'][i]==expected['generated']
        run_counts['logical_decisions']+=expected['generated']
        if r['feed']!=name:
            series=audit['donor_tokens'][name]
            assert [v for _,v in series]==expected['tokens']
            run_counts['overridden']+=sum(x!=y for x,y in series)
            run_counts['ignored_stop']+=sum(x in spec['eos'] and y not in spec['eos'] for x,y in series)
        else:
            values=audit['decision'][name]
            assert len(values)==expected['generated']
            assert all(abs(a-b)<1.e-7 for a,b in zip(values[0],audit['last'][i],strict=True))
            assert all(abs(fmean(col)-b)<2e-6 for col,b in
                       zip(zip(*values,strict=True),audit['decision_mean'][i],strict=True))
    run_counts['padded_decisions']+=50*audit['steps_taken']
    run_counts['outputs']+=len(outputs)
    run_counts['requests']+=1


def grades(spec,record,label,counts):
    verify_audit(spec,record,counts)
    cols=spec['settings']['ids']
    audit=record['audit']
    raw=record['outputs']
    values={};tokens={};gate={}
    code=[{} for _ in range(24)]
    eq={}
    for key in a.actions():
        y=raw[key];pred=y['pred'];gaps=y['gaps'];ids=y['tokens']
        assert len(gaps)==len(ids)==len(y['top'])==y['generated'] and 1<=len(ids)<=24
        assert all(math.isfinite(t) and t>=0 for t in gaps)
        assert all(type(x)==int and x>=0 for x in ids)
        assert all(x not in spec['eos'] for x in ids[:-1])
        assert y['capped']==(ids[-1] not in spec['eos'])
        assert not y['capped'] or len(ids)==24
        assert eq.setdefault(tuple(ids),pred)==pred
        for t,g,(u,v,x) in zip(ids,gaps,y['top'],strict=True):
            assert u!=v and x==t and (x==u or g==0)
        result=score('cord',pred,label)
        values[key]=[int(result['correct']),int(result['strict']),int(amount(pred) is None),
                     int(y['capped']),int(gaps[0]==0),int(min(gaps)==0)]
        tokens[key]=[code[t].setdefault(i,len(code[t])) for t,i in enumerate(ids)]
        gate[key]=[audit['prefill'][cols[key]]]+audit['decision'][key]
    return dict(values=values,tokens=tokens,gate=gate)


def anchors(row,levels,j,label,counts):
    for tag,ix in [('L',0),('H',3)]:
        source=levels[ix]['answers'][j]
        assert all(source[k]==row[k] for k in ('key','prompt_sha','user_sha','pack'))
        mapping=schedule(384,levels[ix]['k'])['lookup']['fixed']
        for direction in (0,1):
            for arm in 'BMCO':
                if direction and arm=='B':continue
                key=tag+arm+('' if arm=='B' else str(direction))
                before=source['outputs'][mapping[direction][arm]]
                after=row['outputs'][key]
                counts['historical']+=1
                counts['archive_drift']+=int(any(before[k]!=after[k] for k in ('pred','capped','generated')))
                counts['grade_drift']+=int(score('cord',before['pred'],label)['correct']!=score('cord',after['pred'],label)['correct'])
                counts['first_gap_drift']+=int(before['margin']!=after['gaps'][0])

def generate(root,key):
    for task in plan([key]):checked(task,root)
    spec=read(root/key/'spec.json')
    check_settings(spec)
    split=spec['split']
    reader=spec['model']
    src,base,det=(spec[k] for k in ('source','base','retriever'))
    if split=='train':
        assert src==base=='rktrain'+reader[0] and det=='rktrain3'
        from .receipt_rates import references
        references(root)
    else:
        assert src=='kc'+('sm' if split=='dev' else 'eval')+reader[0]
        assert base=='pc'+split+reader[0] and det=='pc'+split+'3'
    parents=sorted({src,base,det})
    assert spec['parents']=={k:digest(root/k/'spec.json') for k in parents}
    pairs,stats,index=inventory(root,'cord',split)
    if spec['smoke']:pairs=pairs[:1]
    assert spec['stats']==stats and spec['index']==index
    indices={uid:j for j,uid in enumerate(sorted(t[0] for t in pairs))}
    assert len(indices)==len(pairs)==spec['blocks']
    counts=Counter()
    rows=[]
    for i,(uid,labels) in enumerate(pairs):
        data=read(item(root,key,i))
        assert data['parents']=={k:digest(item(root,k,i)) for k in parents}
        previous=read(item(root,src,i))
        old=read(item(root,base,i))
        detector=read(item(root,det,i))
        assert all(v['key']==uid for v in (data,previous,old,detector))
        assert old['uids']==detector['uids']==[z['uid'] for z in labels]
        assert len(data['galleries'])==len(previous['galleries'])==len(detector['orders'])==2
        equal=len({amount(z['totals'][0]) for z in labels})==1
        for f,(gal,hist,preview) in enumerate(zip(data['galleries'],previous['galleries'],detector['orders'],strict=True)):
            assert preview['flip']==f and len(preview['signals'])==2
            assert gal['visual']==old['value'][::1-2*f]==hist['visual']
            levels=planner(old['weights'][::1-2*f])
            assert gal['levels']==[levels[0],levels[3]]
            for m,g in zip(levels,hist['levels'],strict=True):assert all(m[k]==g[k] for k in m)
            assert len(gal['answers'])==4
            for j,record in enumerate(gal['answers']):
                one,two=divmod(j,2)
                prompt=request('cord',labels,one,two)
                assert record['key']==j and record['prompt_sha']==sha256(prompt.encode()).hexdigest()
                ref=preview['prompts'][j]
                assert record['user_sha']==sha256(str(ref['user']).encode('ascii')).hexdigest()
                slot=request_choice(prompt,preview['signals'])
                label=labels[one^two]
                anchors(record,hist['levels'],j,label,counts)
                result=grades(spec,record,label,counts)
                if record['controls']:
                    assert spec['smoke'] and f==j==i==0
                    controls=record['controls']
                    assert controls['permutation']['n']==50 and controls['permutation']['cos']>.97
                    assert len(controls['bare'])==32 and set(controls['sdpa'])==set('LH')
                    counts['permutation_changes']=sum(controls['permuted'][k]['tokens']!=record['outputs'][k]['tokens'] for k in a.actions())
                    counts['unbatched_top_differences']=sum(not x for t in controls['bare'].values() for x in t['match'])
                else:assert not (spec['smoke'] and f==j==i==0)
                rows.append(dict(group=indices[uid],display=f,prompt=j,same_total=equal,
                                 slot=slot,annotated=one^two^f,**result))
    rows.sort(key=lambda r:r['group'])
    assert counts['historical']==14*len(rows) and counts['outputs']==32*len(rows)
    data=dict(name=key,reader=reader,partition=split,dataset='cord',groups=len(indices),
              columns=list(a.COLUMNS),examples=rows)
    a.validate(data)
    return data,dict(counts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+')
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    os.umask(0o077)
    for key in args.keys:
        assert key in ['vf'+s+m for s in ('sm','eval','train') for m in '37']
        observations,counts=generate(args.work,key)
        out=args.work/'graded'/'common'/(key+'.json.gz')
        store_grade(observations,out)
        assert a.read(out)==observations
        print(key,counts)

