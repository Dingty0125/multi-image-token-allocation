"""Grade a completed capture only. All references stay outside the reader."""
import argparse
import json
from collections import Counter
from pathlib import Path
from . import fetch_records as audit
from .balanced_compare import mark
from .long_answers import references,source,flow
from .score import item,digest,read,store_grade
from window_design import digest as content

TARGET=source.DATA/'fetch-answers.json.gz'


def grades(answers,groups,c,check=None):
    out=[]
    for y in answers:
        scores=[mark(y,labels,check) for labels in groups]
        out.append(scores)
        c.update(inputs_graded=len(groups),calls=1,steps=y['generated'],
                 first=int(y['margin']==0),ties=int(0 in y['gaps']),caps=int(y['capped']),
                 final_stop=int(not y['capped'] and y['generated']==32))
    return out


def differences(base,other,info,groups,stats,name,check):
    c=stats.setdefault(name,dict(counters=Counter(),cos=[],shift=[]))
    counts=c['counters']
    c['cos'].extend(info['cos'])
    c['shift'].extend(info['max_abs'])
    for a,b in zip(base,other,strict=True):
        x,y=grades([a,b],groups,Counter(),check)
        assert len(x)==len(y)==1
        counts.update(rows=1,first=int(a['tokens'][0]!=b['tokens'][0]),
                      sequence=int(a['tokens']!=b['tokens']),stop=int(a['capped']!=b['capped']),
                      gaps=int(a['gaps']!=b['gaps']),response=int(a['pred']!=b['pred']),
                      grade=int(x[0][0]!=y[0][0]),literal=int(x[0][1]!=y[0][1]))


def sensitivity(cell,groups,stats,check):
    diagnostics=cell['controlled']['checks']
    base=cell['ordinary']['output']['answers']
    solo=diagnostics['single']
    other=[q['answers'][0] for q in solo['outputs']]
    differences(base,other,solo['first'],groups,stats,'single',check)
    for key in ('math','unforced'):
        q=diagnostics[key]
        native=[base[j] for j in (4,19,15,20)]
        differences(native,q['output']['answers'],q['first'],groups,stats,key,check)


def evaluate(root,z,check=None):
    """The log and original rankings must already have passed the complete raw replay."""
    dev=z['mode']=='dev'
    name=z['key']
    assert name==audit.KEY[z['mode']]
    n=z['counts']['blocks']
    assert z['commits']==content([digest(item(root,name,j)) for j in range(n)])
    assert (root/(name+'.log')).is_file() and digest(root/(name+'.log'))==z['clock']['log']
    refs=references(root,dev)
    criteria={}
    if dev:obj=None
    else:
        physical,_=source.combined(root)
        flow.validate(physical)
        obj=dict(physical=content(physical),actions=audit.d.NAMES,external=[],long=[])
    seen=Counter()
    counters=Counter()
    for j in range(n):
        r=read(item(root,name,j))
        p=r['panel']
        labels=refs.pop((p,r['input']))
        if not dev:
            e=physical[p][seen[p]]
            assert e['file']==r['input'] and e['unit']==r['unit']
        row=[]
        for i,(entry,(key,kind,groups)) in enumerate(zip(r['inputs'],labels,strict=True)):
            y=entry['cells'][0]['ordinary']
            assert y['identity']['visible']['question_sha']==key
            if dev:
                for cell in entry['cells']:sensitivity(cell,groups,criteria,check)
            else:
                # Validate the actual input before linking any grade to the physical table.
                _,pair,w=audit.ref.rerank(e['scores'][i])
                assert entry['pair']==pair and entry['winner']==w
                assert len(e['targets'][i])==len(groups)
                assert y['identity']['visible']['words']==e['length'][i]
                scored=grades(y['output']['answers'],groups,counters,check)
                assert len(scored)==21
                row.append(dict(format=kind,ordered=pair,winner=w,words=y['identity']['words'],answers=scored))
        if not dev:
            assert len(row)==len(e['targets'])
            obj[p].append(dict(file=e['file'],records=row))
        seen[p]+=1
    assert not refs
    if dev:
        assert seen==dict(external=1,long=1)
        for name,trial in criteria.items():
            trial['min_cos']=min(trial['cos'])
            assert len(trial['shift'])==len(trial['cos'])==trial['counters']['rows']==(84 if name=='single' else 16)
        assert criteria['math']['min_cos']>.99
        return None,criteria
    assert seen==dict(external=121,long=398) and counters['calls']==50253
    assert counters['steps']==z['decoded_from_blocks']['tokens']
    return obj,counters


def replay(root,mode,check=None):
    dev=audit.check(root,'dev')
    _,controls=evaluate(root,dev,check if mode=='dev' else None)
    dev['calibration']=controls
    if mode=='dev':return None,dev
    assert mode=='panel' and dev['forecast']['fits']
    z=audit.check(root,mode,dev)
    obj,c=evaluate(root,z,check)
    z['scoring']=c
    return obj,z


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--mode',choices=('dev','panel'),required=True)
    p.add_argument('--export',type=Path)
    args=p.parse_args()
    result,stats=replay(args.work,args.mode)
    print(json.dumps(stats,sort_keys=True,allow_nan=False))
    if args.export:
        if result is None:raise ValueError('No evaluation records in development')
        store_grade(result,args.export)
