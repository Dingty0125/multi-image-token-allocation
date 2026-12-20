"""Replay the authors' public evaluator on archived native generations, with a pinned source digest."""
from collections import Counter
import argparse
from hashlib import sha1, sha256
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
from .score import DOC, checked, grade, item, plan, read, selection

PROJECT = 'rubenpt91/MP-DocVQA-Framework'
COMMIT = '7939f521fe5a82a442f54831b1c0e96daab331d9'
BLOB = '3c6139e6e7f0b2ebc203fa7dbe0dc559dc37fb97'
DIGEST = '481fe17e8d443a6dcf852b8348fcf06b7973ac1e99336f230a749008e992bf70'


def reference(path):
    buf = path.read_bytes()
    if sha256(buf).hexdigest()!=DIGEST or sha1(f'blob {len(buf)}\0'.encode()+buf).hexdigest()!=BLOB:
        raise ValueError('expected metrics.py from '+PROJECT+' at '+COMMIT)
    spec = importlib.util.spec_from_file_location('pinned_scores',path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(buf, 'metrics.py', 'exec'), module.__dict__)
    evaluator = module.Evaluator()
    checks = evaluator.get_metrics([['aa'],['none'],['b'],['AB'],['Åå']],['ab',' None ','',' ab ','åÄ'])
    assert checks=={'accuracy':[0,0,0,1,0],'anls':[.5,0,0,1,.5]}
    return evaluator


def answers(root, key):
    for task in plan([key]):
        checked(task,root)
    index=root/'mp_data/index.json'
    assert sha256(index.read_bytes()).hexdigest() == read(root/key/'spec.json')['index']
    clusters=selection(read(index)['rows'],False,0,0)
    for i, cluster in enumerate(clusters):
        raw=read(item(root,key,i))
        assert raw['key']==cluster['key']
        for g,r in zip(cluster['galleries'],raw['galleries'],strict=True):
            assert r['pages']==g['pages']
            for ref,q in zip(g['items'],r['questions'],strict=True):
                assert ref['qid']==q['qid']
                values=q['main']+q['ordinary']+q['single']+[q['dense']]+list(q['controls'].values())
                assert len(values)==(22 if key.endswith('s') else 24)
                yield ref['labels'],[v['pred'] for v in values]


def compare(evaluator, root, key):
    counts=Counter(requests=0,answers=0,equal_half=0,empty=0,sentinel=0,
                   mismatched_anls=0,mismatched_accuracy=0)
    for refs, preds in answers(root,key):
        counts['requests']+=1
        other=evaluator.get_metrics([refs]*len(preds),preds)
        for pred,anls,exact in zip(preds,other['anls'],other['accuracy'],strict=True):
            local=grade(pred,refs)
            counts.update(answers=1, equal_half=int(anls==.5), empty=int(not pred.strip()),
                          sentinel=int(pred.strip().lower()=='none'),
                          mismatched_anls=int(anls!=local['anls']),
                          mismatched_accuracy=int(exact!=local['correct']))
    assert counts['requests']==834
    return dict(counts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--metrics',type=Path,required=True)
    p.add_argument('--readers',nargs='+',choices=DOC,default=DOC)
    args=p.parse_args()
    engine=reference(args.metrics)
    results={key:compare(engine,args.work,key) for key in args.readers}
    body=dict(project=PROJECT,commit=COMMIT,git_blob=BLOB,sha256=DIGEST,editdistance=version('editdistance'),
              answer_type='default string',readers=results)
    print(json.dumps(body,sort_keys=True,indent=2))
    if any(row[k] for row in results.values() for k in ('mismatched_anls','mismatched_accuracy')):
        raise ValueError('disagreement with pinned evaluator')


if __name__=='__main__':
    main()
