"""Rebuild the one-emission-per-input width experiment from a GPU run and its parents."""
from collections import Counter
from pathlib import Path
import argparse,os
from analysis import balanced_inputs as a
from . import balanced_layout as layout, balanced_compare as compare, preview
from .score import item,read,digest,checked,plan,selection,store_grade,check_modules


EXTRA=sorted({v for n in a.SIZES for v in a.dp.menu(n)})
assert len(EXTRA)==22


def manifest(work,key):
    check_modules()
    assert key in ['bp'+t+m for t in ('sm','eval') for m in a.MODELS]
    for task in plan([key]):checked(task,work)
    spec=read(work/key/'spec.json')
    dev=spec['smoke']
    tag='sm' if dev else 'eval'
    m=key[-1]
    assert key=='bp'+tag+m
    idx=work/'mp_data/index.json'
    assert digest(idx)==spec['index']
    parts=selection(read(idx)['rows'],dev,0,int(dev))
    parent=read(work/spec['source']/'spec.json')
    assert len(parts)==spec['blocks']==parent['blocks']
    assert parent['revisions']==spec['revisions']
    assert spec['extra']==(EXTRA if dev else []) and spec['cap']==32
    prior={}
    for name,seal in spec['parents'].items():
        other=work/name/'spec.json'
        z=read(other)
        assert digest(other)==seal and z['index']==spec['index'] and z['versions']==spec['versions']
        assert z['smoke']==dev and z['questions']==spec['questions']
        assert z['blocks']==spec['blocks'] and z['split']==spec['split']
        for k,v in z['sources'].items():assert prior.setdefault(k,v)==v
    assert prior.items()<=spec['sources'].items()
    assert set(spec['sources'])-set(prior)=={'balanced_run.py','balanced_pack.py','balanced_design.py','ordinary_proof3.py'}
    hist=Counter(len({r['qsha'] for r in g['items']}) for p in parts for g in p['galleries'])
    assert hist==({1:1} if dev else a.SIZES) and {str(k):v for k,v in hist.items()}==spec['sizes']
    assert sum(hist.values())==spec['galleries'] and sum(k*v for k,v in hist.items())==spec['unique']
    assert spec['eos'] and sorted(set(spec['eos']))==spec['eos'] and all(type(v) is int for v in spec['eos'])
    if not dev:compare.check_side(work,m)
    return spec,parts,tag,m


def routes(q,ref,s0,s1,smoke):
    main,chooser=s0,s1
    assert ref['qid']==q['qid']==main['qid']==chooser['qid']
    assert ref['qsha']==q['question_sha']==main['question_sha']==chooser['question_sha']
    assert main['signals']['ll']==chooser['large']
    picked={}
    for term,k in [('small',96),('large',192)]:
        z=chooser[term]
        slot,tie=preview.check(z,k,smoke)
        assert slot==int(z['scores'][1]>z['scores'][0]) and (not tie or slot==0)
        assert 1-slot==int(z['scores'][0]>=z['scores'][1])
        picked[term]=slot
    picked['extra_text']=chooser['large']['extra_text']
    assert picked['extra_text']==chooser['small']['extra_text']
    return picked


def generate(work,key,root,check=None):
    if not __debug__:raise RuntimeError('assertions required')
    spec,parts,tag,m=manifest(work,key)
    dev=spec['smoke']
    if not dev:
        base,cost=a.cohort(root)
        for code in a.MODELS:
            _,control=generate(work,'bpsm'+code,root)
            assert control['reverse']==26 and control['first_match'] and control['matched_dense']
    groups={u:i for i,u in enumerate(sorted(q['key'] for q in parts))}
    eos=spec['eos']
    drift={k:Counter() for k in a.comparator(m)}
    stats=dict(key=key,groups=len(parts),questions=0,unique=0,galleries=0,calls=0,seconds=0.,tokens=0)
    rows=[];decoded={}
    for i,unit in enumerate(parts):
        obj=read(item(work,key,i))
        assert unit['key']==obj['key'] and obj['seconds']>0
        stats['seconds']+=obj['seconds']
        assert obj['parents']=={k:digest(item(work,k,i)) for k in spec['parents']}
        previous={k:read(item(work,k,i)) for k in spec['parents']}
        assert all(z['key']==unit['key'] and len(z['galleries'])==len(unit['galleries']) for z in previous.values())
        assert previous['pw'+tag+'3']['parent']==obj['parents']['mpp'+tag+'3']
        earlier={} if dev else compare.side_inputs(work,m,i,unit)
        initial=stats['calls']
        for j,(inp,out) in enumerate(zip(unit['galleries'],obj['galleries'],strict=True)):
            src,ref3,pw=[previous[k]['galleries'][j] for k in (spec['source'],'mpp'+tag+'3','pw'+tag+'3')]
            assert src['pages']==ref3['pages']==inp['pages'] and pw['visual']==ref3['metadata']['visual']
            checks=layout.check_gallery(src,inp,out,m,spec['extra'])
            other=[{}] if dev else compare.historical(m,earlier,j,src,out['mask'])
            for t,(item0,r,p,q) in enumerate(zip(checks,other,ref3['questions'],pw['questions'],strict=True)):
                ref,old,log,reader_text,first=item0
                picked=routes(old,ref,p,q,dev)
                if m!='s':assert old['user_sha']==p['user_sha']
                stats['questions']+=1
                if first:
                    stats['unique']+=1
                    for name,emission in log['answers'].items():
                        y=layout.trace(emission,eos)
                        raw=tuple(y['tokens'])
                        assert decoded.setdefault(raw,y['pred'])==y['pred']
                        stats['calls']+=1
                        stats['tokens']+=y['generated']
                if dev:
                    assert first and not r
                    stats.update(layout.controls(log,old,eos,m=='s'))
                    continue
                assert not log['controls']
                encoded={name:compare.mark(y,ref['labels'],check) for name,y in log['answers'].items()}
                for col,(arm,v) in r.items():
                    drift[col].update(compare.delta(v,log['answers'][arm],ref['labels'],eos))
                rec=dict(group=groups[unit['key']],gallery=stats['galleries'],iteration=t,
                         reader_text=reader_text,calls=encoded,**picked)
                rows.append((rec,(tuple(inp['pages']),ref['qsha'])))
            stats['galleries']+=1
        assert stats['calls']-initial==obj['calls']
    for field in ('questions','unique','galleries','calls'):
        assert stats[field]==spec['actions' if field=='calls' else field]
    if dev:
        assert not rows and stats['unique']==stats['galleries']==1
        return None,stats
    rows.sort(key=lambda t:t[0]['group'])
    units={}
    for rec,uid in rows:rec['input']=units.setdefault(uid,len(units))
    assert len(units)==831
    z=dict(version=1,model=m,columns=list(a.CALL),order=a.pages.link.digest(base),rows=[row for row,_ in rows],
           drift={k:dict(v) for k,v in drift.items()})
    return a.validate(z,m,base,cost),stats


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('work'))
    parser.add_argument('jobs',nargs='+',choices=['bp'+stage+m for stage in ('sm','eval') for m in a.MODELS])
    args=parser.parse_args()
    os.umask(0o077)
    root=args.work/'graded'
    for task in args.jobs:
        z,counts=generate(args.work,task,root)
        if z is not None:
            output=root/a.filename(task[-1])
            store_grade(z,output)
            assert a.pages.link.read(output)==z
        print(counts)
