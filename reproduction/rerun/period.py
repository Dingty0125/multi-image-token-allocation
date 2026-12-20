"""Regrade a retrospective sensitivity, keeping raw grades next to the alternative."""
import argparse
import os
from pathlib import Path

from . import score as source
from analysis import period


def clean(text):
    return text.lower().strip().removesuffix('.').strip()


def record(pred,labels):
    text=pred['pred']
    before=source.grade(text,labels)
    after=source.grade(clean(text),list(map(clean,labels)))
    return [int(text.strip().endswith('.')),int(before['correct']),int(after['correct']),
            before['anls'],after['anls'],int(pred['capped'])]


def generate(root,key):
    assert key in source.DOC
    original=source.generate(root,key)
    clusters=source.selection(source.read(root/'mp_data/index.json')['rows'],False,0,0)
    order={k:j for j,k in enumerate(sorted(c['key'] for c in clusters))}
    display=0
    rows=[]
    lookup={(x['group'],x['display'],x['iteration']):x for x in original['examples']}
    for i,c in enumerate(clusters):
        batch=source.read(source.item(root,key,i))
        assert c['key']==batch['key']
        for gallery,g in zip(c['galleries'],batch['galleries'],strict=True):
            for j,(meta,q) in enumerate(zip(gallery['items'],g['questions'],strict=True)):
                assert meta['qid']==q['qid']
                group=order[c['key']]
                ref=lookup[group,display,j]
                d=ref['slot']
                answers=q['main']+[q['dense'],q['ordinary'][3+d],q['controls']['equal']]
                labels=meta['labels']
                cells=[record(answer,labels) for answer in answers]
                rows.append(dict(group=group,display=display,iteration=j,slot=d,
                                 references=len(labels),terminal=sum(t.strip().endswith('.') for t in labels),
                                 cells=cells))
            display+=1
    rows.sort(key=lambda t:(t['group'],t['display'],t['iteration']))
    data=dict(name=key,groups=len(clusters),examples=rows)
    period.check(data,original)
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=source.DOC)
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    os.umask(0o077)
    source.check_modules()
    for key in args.keys:
        path=args.work/'graded'/'period'/(key+'.json.gz')
        source.store_grade(generate(args.work,key),path)
        print(path)
