"""Regrade the original two-page answers while allowing the literal reserved word."""
import argparse
from collections import Counter
import os
from pathlib import Path
from analysis import reserved as app
from . import document_mix as audit, execution as ex
from .score import grade,read,item,store_grade
from mp_design import lev


def scores(labels,text):
    primary=grade(text,labels)
    pred=text.lower().strip()
    before=(primary['anls'],primary['correct'])
    if pred!='none':return before,before
    assert before==(0,0)
    labels=[w.lower().strip() for w in labels]
    s=max(1.-lev(k,pred)/max(len(k),len(pred)) for k in labels)
    return before,(s if s>=.5 else 0.,int(pred in labels))


def paired(work,parts):
    """Use the same per-component order as the two original grading paths."""
    for i,part in sorted(enumerate(parts),key=lambda ix:ix[1]['key']):
        blocks=[read(item(work,k,i)) for k in ('dmeval3','paeval3','mppeval3','kdeval3')]
        assert all(b['key']==part['key'] for b in blocks)
        for g,a,b,m,r in zip(part['galleries'],*(u['galleries'] for u in blocks),strict=True):
            for j,(ref,v,u,y) in enumerate(zip(g['items'],a['questions'],b['questions'],m['questions'],strict=True)):
                assert ref['qid']==v['qid']==u['qid']==y['qid']
                assert ref['qsha']==v['qsha']==u['qsha']==y['question_sha']
                assert u['pack']==v['pack']==y['pack']
                raw=dict(mix=v['answers'],live=u['answers'],prior={'dense':y['dense']})
                for arm in app.ARMS['live']:
                    if arm=='dense':continue
                    k,price=ex.procedure(arm)
                    choice=u['answers'][arm]['pick']
                    assert (choice is None)==(price==0)
                    direct=ex.schedule(768,k)['lookup']['native'][choice if price else 0]
                    level=r['levels'][k//192-1]
                    x=level['answers'][j]
                    assert level['k']==k and x['key']==ref['qid'] and x['user_sha']==y['user_sha']
                    raw['prior'][arm]=x['outputs'][direct['O' if price else 'B']]
                yield part['key'],ref['labels'],raw


def scan(records,z,pa,eos,check=None):
    counts={p:Counter(calls=0,blank=0,sentinel=0,half=0,first_tie=0,length32=0,cap=0,
                      cap_tie=0,new_score=0,new_exact=0) for p in app.ARMS}
    changes={p:[] for p in app.ARMS}
    ids={}
    accepted=0
    for i,((key,labels,raw),r,p) in enumerate(zip(records,z['rows'],pa['rows'],strict=True)):
        assert ids.setdefault(key,len(ids))==r['group']==p['group']
        assert labels and all(type(k) is str for k in labels)
        accepted+=int(any(k.lower().strip()=='none' for k in labels))
        for k,arms in app.ARMS.items():
            assert set(raw[k])==set(arms)
            row=r if k=='mix' else p[k]
            for j,name in enumerate(arms):
                answer=raw[k][name]
                if k!='prior':audit.valid(answer,eos)
                tie=int(answer['margin']==0)
                cap=int(answer['capped'])
                assert row['cap'][j]==cap and row['tie'][j]==tie
                text=answer['pred']
                before,after=scores(labels,text)
                if check is not None:check(labels,text,before,after)
                assert (row['score'][j],row['exact'][j])==before
                pred=text.lower().strip()
                counts[k].update(calls=1,blank=int(not pred),sentinel=int(pred=='none'),half=int(before[0]==.5),
                                 first_tie=tie,length32=int(answer['generated']==32),cap=cap,cap_tie=tie*cap,
                                 new_score=int(after[0]!=before[0]),new_exact=int(after[1]!=before[1]))
                if before!=after:
                    assert pred=='none' and before==(0,0)
                    changes[k].append([i,j,*after])
    assert len(ids)==173 and i==833
    return dict(version=1,digest=dict(mix=app.dm.links.digest(z),execution=app.dm.links.digest(pa)),
                counts={k:dict(v) for k,v in counts.items()},changes=changes,records=834,accepted=accepted,
                arms={k:list(v) for k,v in app.ARMS.items()})


def generate(work,root,check=None):
    if not __debug__:raise RuntimeError('assertions required')
    z,pa,_=app.inputs(root)
    assert z==audit.generate(work,app.dm.KEY,root)[0]
    assert pa==ex.actual(work,'paeval3')[0]
    spec,parts=ex.controls(work,'paeval3')
    eos=read(work/app.dm.KEY/'spec.json')['eos']
    assert spec['cap']==32 and eos
    data=scan(paired(work,parts),z,pa,eos,check)
    app.apply(z,pa,data)
    return data


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    path=args.work/'graded'
    delta=generate(args.work,path)
    store_grade(delta,path/app.NAME)
    print(delta['counts'])
