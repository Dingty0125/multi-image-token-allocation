"""Check the follow-up developer control and reproduce anonymous text equivalence classes."""
import argparse
import json
from pathlib import Path
from .score import read,digest,check_modules
from .inputs import HERE
import window_design as d
import session_design as sd


def references(work):
    index=work/'mp_data/index.json'
    groups,_,_=d.schedule(read(index)['rows'],'window',False)
    assert len(groups)==119
    spec=read(work/'aoweval3/spec.json')
    assert spec['index']==digest(index) and spec['order']==d.digest(groups)
    labels={}
    result=[]
    used=set()
    for i,b in enumerate(groups):
        a,z=b['galleries']
        assert a['items']==z['items'] and a['pages']==z['pages'][::-1]
        prompts=[x['qsha'] for x in a['items']]
        assert len(prompts)==len(set(prompts))==4
        old=read(work/'aoweval3'/f'{i:04d}.json')
        assert old['key']==b['key'] and len(old['galleries'])==2
        for view in old['galleries']:
            assert [x['question_sha'] for x in view['target']]==prompts
        used.update(a['pages'])
        result.append([labels.setdefault(k,len(labels)) for k in prompts])
    timing=sd.profile_groups(read(index)['rows'])
    assert len(timing)==21 and len(used)==238
    assert len({p for v in timing for p in v['pages']})==42
    assert not used.intersection(p for v in timing for p in v['pages'])
    q=[x['qsha'] for v in timing for x in v['items']]
    assert len(q)==42 and sum(k in labels for k in q)==2 and len(labels)==465
    return result


def check(work,snapshot):
    check_modules()
    base=work/'cssm3'
    ref=read(base/'0000.json')['galleries']
    assert snapshot['spec']==digest(base/'spec.json') and snapshot['prior']==digest(base/'0000.json')
    assert snapshot['version']==1 and snapshot['program']==digest(HERE/'programs/session_single.py')
    assert len(ref)==len(snapshot['panels'])==2
    first=[];alignment=[]
    for old,new in zip(ref,snapshot['panels'],strict=True):
        assert new['chosen']==old['bank']['small'] and new['visual']==old['metadata']['visual']
        parent=dict(old['scorer'])
        probe=parent.pop('single')
        assert probe['record']['steps']==1
        rows=[dict(index=0,values=probe['record'],test=probe['check'])]
        rows.extend(dict(index=i+1,values=v['scores']['split']) for i,v in enumerate(old['records']))
        assert len(rows)==5 and all(x['values']['steps']>1 for x in rows[1:])
        a,b=new['passes']
        assert a==dict(rows=rows,state=parent) and b==dict(rows=rows[::-1],state=parent)
        for t in (a['rows'][0],b['rows'][-1]):
            first.append(t['test']['first'])
            alignment.append(t['test']['alignment'])
    assert min(first)>.99 and max(alignment)<.0001
    return dict(parents=4,scored=20,reverse=10,single=4,alignment=max(alignment),cosine=min(first))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('keep assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.work,read(args.work/'session-single.json'))))
    assert references(args.work)==read(HERE.parent/'data/arrival/question-links.json')
