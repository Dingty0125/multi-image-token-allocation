"""Reconstruct route choices and matched physical response columns on original two-page inputs."""
import argparse
from collections import Counter,defaultdict
import math,os
from pathlib import Path
from analysis import same_page_inputs as app
from . import score,preview,repeats
from .score import read,item,selection,digest,store_grade
from .reserved import scores
from native_pairs_design import COUNTS,ANCHORS,orientation
from mp_design import inventory


def answers(q):
    """Column parity 0,1 indicates which display slot receives the specified priority."""
    x=q['ordinary']
    y=q['main']
    assert len(x)==5 and len(y)==13
    assert COUNTS==(48,192,336,384,0) and ANCHORS==(0,4,8,9,10)
    ids=[orientation(i) for i in (0,1)]
    seq=[x[1],y[4],q['controls']['equal'],x[2],x[0],x[3],x[4]]
    for code,pair in app.PAIR.items():
        assert pair==tuple(t[code] for t in ids)
        seq.extend(y[k] for k in pair)
    assert len(seq)==app.WIDTH
    return seq


def marks(records,labels,c,check):
    out=dict(score=[],exact=[],tie=[],cap=[],literal=[])
    for j,x in enumerate(records):
        word=x['pred'].lower().strip()
        before,after=scores(labels,x['pred'])
        if check is not None:check(labels,x['pred'],before,after)
        assert 1<=x['generated']<=32 and (not x['capped'] or x['generated']==32)
        assert math.isfinite(x['margin']) and x['margin']>=0
        out['score'].append(before[0])
        out['exact'].append(before[1])
        out['tie'].append(int(x['margin']==0))
        out['cap'].append(int(x['capped']))
        c.update(calls=1,blank=int(not word),sentinel=int(word=='none'),half=int(before[0]==.5),
                 tie=out['tie'][-1],cap=out['cap'][-1],length32=int(x['generated']==32),
                 overlap=out['tie'][-1]*out['cap'][-1],
                 new_score=int(after[0]!=before[0]),new_exact=int(after[1]!=before[1]))
        if before!=after:
            assert word=='none' and before==(0,0)
            out['literal'].append([j,after[0]])
    return out


def routes(work,parts):
    """Read only question likelihoods for orientation, before loading the answers for grading."""
    choices={}
    for i,part in enumerate(parts):
        q=read(item(work,'pweval3',i))
        prev=read(item(work,'mppeval3',i))
        assert q['key']==part['key']==prev['key']
        assert q['parent']==digest(item(work,'mppeval3',i))
        for g,p,r in zip(part['galleries'],q['galleries'],prev['galleries'],strict=True):
            for who,v,t in zip(g['items'],p['questions'],r['questions'],strict=True):
                assert who['qid']==v['qid']==t['qid'] and who['qsha']==v['question_sha']==t['question_sha']
                assert t['signals']['ll']==v['large']
                picks={k:preview.check(v[k],n,False)[0] for k,n in zip(app.ROUTES,(96,192))}
                assert who['qid'] not in choices
                choices[who['qid']]=picks
    assert len(choices)==834
    return choices


def generate(work,root,check=None):
    if not __debug__:raise RuntimeError('assertions required')
    index=work/'mp_data/index.json'
    all_rows=read(index)['rows']
    earlier=inventory(all_rows)
    parts=selection(all_rows,False,0,0)
    assert len(earlier)==396 and len({r['key'] for r in earlier}|{p['key'] for p in parts})==569
    ids={s:i for i,s in enumerate(sorted(t['key'] for t in parts))}
    assert len(parts)==len(ids)==173
    choices=routes(work,parts)
    spec=app.order(root)
    assert app.link.digest(repeats.reconstruct(work))==spec['execution/repeats.json.gz']
    decisions,_,_=preview.generate(work,'pweval3')
    assert app.link.digest(decisions)==spec['preview/pweval3.json.gz']
    reached={}
    for m in app.MODELS:
        key='mppeval'+m
        assert app.link.digest(score.generate(work,key))==spec[m]
        q=read(work/key/'spec.json')
        assert q['blocks']==173 and q['questions']==834 and not q['smoke']
        assert q['max_answer']==32 and q['index']==digest(index)
        reached[m]=key
    counts={m:Counter() for m in app.MODELS}
    logs=[]
    display=0
    for i,part in enumerate(parts):
        blocks={m:read(item(work,k,i)) for m,k in reached.items()}
        assert all(b['key']==part['key'] and len(b['galleries'])==len(part['galleries']) for b in blocks.values())
        for j,g in enumerate(part['galleries']):
            page=tuple(g['pages'])
            data={m:b['galleries'][j] for m,b in blocks.items()}
            assert all(tuple(d['pages'])==page and len(d['questions'])==len(g['items']) for d in data.values())
            for t,ref in enumerate(g['items']):
                readers={}
                texts={}
                for m,d in data.items():
                    rec=d['questions'][t]
                    assert rec['qid']==ref['qid'] and rec['question_sha']==ref['qsha']
                    seq=answers(rec)
                    readers[m]=marks(seq,ref['labels'],counts[m],check)
                    texts[m]=[r['pred'] for r in seq]
                r=dict(group=ids[part['key']],gallery=display,iteration=t,target=ref['page'],
                       readers=readers,**choices[ref['qid']])
                logs.append((r,(page,ref['qsha']),texts))
            display+=1
    logs.sort(key=lambda v:v[0]['group'])
    aliases={}
    occurrences=defaultdict(list)
    for j,(r,sig,_) in enumerate(logs):
        r['input']=aliases.setdefault(sig,len(aliases))
        occurrences[r['input']].append(j)
    duplicates=[v for v in occurrences.values() if len(v)>1]
    changed={m:[] for m in app.MODELS}
    for i,j in duplicates:
        for m in app.MODELS:
            a,b=logs[i][2][m],logs[j][2][m]
            changed[m].append([t for t in range(app.WIDTH) if a[t]!=b[t]])
    z=dict(version=1,columns=app.COLUMNS,rows=[v[0] for v in logs],digests=spec,
           counts={m:dict(v) for m,v in counts.items()},duplicates=duplicates,duplicate_changes=changed)
    return app.check(z,root)


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    root=args.work/'graded'
    z=generate(args.work,root)
    store_grade(z,root/app.FILE)
    assert app.read(root)==z
    print('Validated',len(z['rows']),'records with',app.WIDTH,'columns per reader')
