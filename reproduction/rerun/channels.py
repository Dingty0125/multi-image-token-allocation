"""Regrade all nine frozen actions. Compare every native diagonal with the corresponding split call."""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
import os
from pathlib import Path
from analysis import channel_inputs as data
from .score import read,digest,item,store_grade
from .balanced_compare import mark
from . import channel_checks as check
from . import arrival

DEV=('chsm3','chsm7')
EVAL=('cheval3','cheval7')
KEYS=DEV+EVAL


def drift(t,u):
    flags=[t['tokens'][0]!=u['tokens'][0]]
    flags.extend(t[k]!=u[k] for k in ('tokens','pred','generated','capped','margin','gaps','top'))
    return list(map(int,flags))


def assess(out,old,g,spec,refs,verify,tally,details,tokenbook,display):
    dev=spec['smoke']
    depth=check.layout(out,old,dev,spec['model'][0])
    result=[]
    assert len(g['items'])==len(out['records'])==4
    for j,(rec,r) in enumerate(zip(out['records'],g['items'],strict=True)):
        extra,values=check.prompt(rec,r,dev,out,spec['eos'],depth)
        if dev:
            refs0=rec['native']
            tally.update(reverse=9,native=3,recorded=3*int(j==0))
        else:
            assert len(r['pages'])==1 and r['pages'][0]==g['pages'][(j//2)^display]
            refs0=old['records'][j]['answers']
            tally.update(recorded=3)
        originals=[check.bp.trace(refs0[k],spec['eos']) for k in data.NATIVE]
        for call in values+originals:
            assert tokenbook.setdefault(tuple(call['tokens']),call['pred'])==call['pred']
        changes=[drift(values[i],v) for i,v in zip(data.DIAG,originals,strict=True)]
        for y in changes:tally.update({'anchor_'+k:t for k,t in zip(data.CHANGES,y,strict=True)})
        tally['anchors']+=3
        for t in values:
            tally.update(calls=1,generated=t['generated'],reader_text=extra,visual=384,
                         cap=int(t['capped']),first=int(t['margin']==0),tie=int(0 in t['gaps']),
                         length32=int(t['generated']==32))
        if dev:
            details.append(dict(cosines=[rec['diagnostics'][k]['cosine'] for k in data.NATIVE],
                                maximum=[rec['diagnostics'][k]['maximum'] for k in data.NATIVE],changes=changes))
        else:
            labels=refs[r['qid']]['labels']
            grades=[mark(t,labels,verify) for t in values]
            for i,s in zip(data.DIAG,originals,strict=True):
                base=mark(s,labels,None)
                tally.update(anchor_score=int(grades[i][0]!=base[0]),anchor_literal=int(grades[i][1]!=base[1]))
            words={}
            equivalent=[words.setdefault(t['pred'],len(words)) for t in values+originals]
            result.append(dict(reader_text=extra,calls=grades,drift=changes,equivalence=equivalent))
    if not dev:
        return dict(masks={k:data.src.bits(v) for k,v in out['mask'].items()},records=result)


def gate(z):
    assert z['key'] in DEV and z['counters']['reverse']==z['calls']==72
    assert z['counters']['native']==24 and z['counters']['recorded']==6
    assert len(z['controls'])==8 and z['counters']['anchors']==24
    assert min(c for a in z['controls'] for c in a['cosines'])>.99
    assert 0<z['forward']<z['seconds']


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
        past,selector=data.src.prior(root,m)
        old,_=arrival.generate(work,spec['source'],root)
        assert old==past
    ledger=Counter()
    timing=Counter()
    seconds=forward=0.
    peak=0
    payload=set()
    details=[]
    table=[]
    tokens={}
    for i,part in enumerate(groups):
        record=read(item(work,key,i))
        previous=item(work,spec['source'],i)
        original=read(previous)
        assert record['key']==original['key']==part['key']
        assert record['order']==check.digest(part) and record['parent']==digest(previous)
        assert len(record['galleries'])==2
        check.same(*record['galleries'])
        assert isfinite(record['seconds']) and record['seconds']>=record['forward']>0
        assert record['peak_bytes']>=peak and record['peak_bytes']>0
        assert dev or record['forward']==record['seconds']
        peak=record['peak_bytes']
        forward+=record['forward']
        seconds+=record['seconds']
        local=Counter()
        for display,(out,old,g) in enumerate(zip(record['galleries'],original['galleries'],part['galleries'],strict=True)):
            row=assess(out,old,g,spec,refs,verify,ledger,details,tokens,display)
            local.update(out['timing'])
            payload.add(out['bank']['per_prefix'])
            if not dev:table.append(row)
        assert abs(record['seconds']-record['forward']-local['control'])<1.e-6
        assert record['forward']>=local['main']
        timing.update(local)
    assert ledger['calls']==spec['calls']==len(groups)*72
    assert ledger['recorded']==(6 if dev else 2856)
    kv,=payload
    z=dict(key=key,groups=len(groups),seconds=seconds,forward=forward,peak_bytes=peak,
           per_prefix_bytes=kv,timing=dict(timing),calls=ledger['calls'],counters=dict(ledger),controls=details)
    if dev:return None,z
    assert not details and ledger['anchors']==ledger['recorded']
    obj=dict(key=key,version=1,order=spec['order'],selector=data.src.page.digest(selector),
             reader=data.src.page.digest(past),axes=[48,192,336],changes=list(data.CHANGES),rows=table)
    counts=data.validate(obj,m,past,selector)
    for k,v in counts.items():
        if k not in ('blank','reserved','first_cap','tie_cap'):assert ledger[k]==v,(k,ledger[k],v)
    return obj,z


def save(root,m,obj):
    dst=data.folder(root,m)
    store_grade(obj,dst)
    assert data.src.read_file(dst)==obj
    return dst


if __name__=='__main__':
    os.umask(0o077)
    p=ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',default=Path('work'),type=Path)
    args=p.parse_args()
    root=args.work/'graded'
    for k in args.keys:
        obj,z=generate(args.work,k,root)
        print(k,z)
        if obj is None:gate(z)
        else:print(save(root,k[-1],obj))
