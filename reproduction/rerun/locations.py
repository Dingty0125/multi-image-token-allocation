"""Regrade original and donor-mask readings and verify exact saliency replays."""
from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
from analysis import location_inputs as data, location_policy as rules
from .score import read,digest,item,store_grade
from .balanced_compare import mark
from . import location_checks as check
from .arrival_layout import bp,positions,official
from . import arrival

DEV=('plsm3','plsm7')
EVAL=('pleval3','pleval7')
KEYS=DEV+EVAL


def index(values):
    seen={}
    return [seen.setdefault(x,len(seen)) for x in values]


def assess(out,old,g,spec,refs,verify,totals,controls,fp64,tokenbook):
    dev=spec['smoke']
    bank,error,tests=check.verify_masks(out,dev)
    fp64.extend(tests)
    totals['anchors']+=check.anchors(out,old,dev)
    assert len(g['items'])==len(out['records'])==4
    sets={};repeats={};prefixes={}
    records=[]
    for j,(rec,r,rank) in enumerate(zip(out['records'],g['items'],out['rankings'],strict=True)):
        check.context(rec,r,dev)
        extra=positions(rec,out['metadata'],2,False,bank)
        reduced={k:v for k,v in rank.items() if k!='fp64'}
        key=rec['token_set']
        assert sets.setdefault(key,reduced)==reduced
        assert extra>0
        if dev:
            z=official(rec,spec['eos'],False)
            assert z['reverse']==16
            controls.append(z)
            totals['reverse']+=z['reverse']
        else:
            assert not rec['controls'] and len(r['pages'])==1 and r['pages'][0]==g['pages'][j//2^totals['display']]
        strings={};grades={}
        for k,ids in bank.items():
            t=bp.trace(rec['answers'][k],spec['eos'])
            assert tokenbook.setdefault(tuple(t['tokens']),t['pred'])==t['pred']
            assert prefixes.setdefault(k,rec['shapes'][k]['prefix'])==rec['shapes'][k]['prefix']
            identity=(rec['ids_sha'],tuple(ids))
            value=rec['input_sha'],rec['shapes'][k],t
            assert repeats.setdefault(identity,value)==value
            totals.update(calls=1,generated=t['generated'],reader_text=extra,visual=len(ids),
                          first=int(t['margin']==0),tie=int(0 in t['gaps']),cap=int(t['capped']),
                          stop32=int(t['generated']==32 and not t['capped']))
            if not dev:
                strings[k]=t['pred']
                grades[k]=mark(t,refs[r['qid']]['labels'],verify)
        if not dev:
            sid=index([strings[k] for k in rules.COLUMNS])
            cls=dict(zip(rules.COLUMNS,sid,strict=True))
            records.append(dict(calls=grades,strings=cls,reader_text=extra))
    if dev:return None,error
    return dict(masks={k:data.bits(ids) for k,ids in bank.items()},
                sets=index([q['token_set'] for q in out['records']]),
                users=index([q['ids_sha'] for q in out['records']]),records=records),error


def gate(t):
    assert t['calls']==t['counters']['reverse']==128 and t['counters']['anchors']==8
    assert len(t['controls'])==len(t['fp64'])==8
    assert all(v['cos']>.99 and v['reverse']==16 and not v['changed'] for v in t['controls'])
    assert all(not v['member'] and not v['swaps'] and v['max_raw']<=.0001 and v['max_score']<=.001
               for v in t['fp64'])


def generate(work,key,root,verify=None):
    if not __debug__:raise RuntimeError('assertions required')
    assert key in KEYS
    spec,groups,refs=check.setup(work,key)
    m=key[-1]
    dev=spec['smoke']
    if not dev:
        for k in DEV:
            obj,z=generate(work,k,root)
            assert obj is None
            gate(z)
        past,selector=data.prior(root,m)
        old,_=arrival.generate(work,spec['source'],root)
        assert old==past
    seconds=0.
    totals=Counter()
    table=[]
    diagnostics=[]
    precision=[]
    errors=[]
    tokenbook={}
    for i,part in enumerate(groups):
        record=read(item(work,key,i))
        previous=item(work,spec['source'],i)
        original=read(previous)
        assert record['key']==original['key']==part['key']
        assert record['order']==check.d.digest(part)
        assert record['parent']==digest(previous) and record['seconds']>0
        assert len(record['galleries'])==2
        check.same_order(*record['galleries'])
        seconds+=record['seconds']
        for display,(out,old,g) in enumerate(zip(record['galleries'],original['galleries'],part['galleries'],strict=True)):
            totals['display']=display
            row,error=assess(out,old,g,spec,refs,verify,totals,diagnostics,precision,tokenbook)
            errors.append(error)
            if not dev:table.append(row)
    del totals['display']
    assert totals['calls']==spec['calls'] and len(errors)==2*len(groups)
    assert totals['visual']==(8*(384*15+1536) if dev else 14280*384)
    assert totals['anchors']==(8 if dev else 2856)
    audit=dict(key=key,groups=len(groups),galleries=len(errors),seconds=seconds,calls=totals['calls'],
               counters=dict(totals),controls=diagnostics,fp64=precision,roundoff=max(errors))
    if dev:return None,audit
    assert not diagnostics and not precision
    obj=dict(key=key,version=1,order=spec['order'],selector=data.page.digest(selector),
             reader=data.page.digest(past),columns=list(rules.COLUMNS),rows=table)
    counts=data.validate(obj,m,past,selector)
    for k,v in totals.items():assert counts[k]==v
    return obj,audit


def save(root,m,obj):
    dst=data.folder(root,m)
    store_grade(obj,dst)
    assert data.read_file(dst)==obj
    return dst


if __name__=='__main__':
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='+',choices=KEYS)
    parser.add_argument('--work',default=Path('work'),type=Path)
    args=parser.parse_args()
    folder=args.work/'graded'
    for k in args.keys:
        obj,z=generate(args.work,k,folder)
        print(k,z)
        if obj is None:gate(z)
        else:print(save(folder,k[-1],obj))
