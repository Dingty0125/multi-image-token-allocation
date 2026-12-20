"""Grade both displays in the order interventions and extract sufficient ranking statistics."""
import argparse
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path

from .score import (checked,digest,grade as doc_grade,item,plan,read,selection,store_grade)
from .inputs import check_modules
from controls.turnover import compare
from analysis.orders import DATA
from implicit_design import cases,grade as chart_grade
from observed_design import NAMES,policy,recipe
from presentation_design import NAMES as STABLE, SITES,paired_plan,flagged
from twoblock_design import POL,paired,LABELS
from mp_design import H,W

KEYS=tuple(k+m for k in ('obtest','vqtest','vdeval','b2qtest','b2deval') for m in '37')
COND='L0.conditional'
CUT='L1.final'

def mark(outputs,ref,doc,names):
    assert set(outputs)==set(names)
    pred=[outputs[k]['pred'] for k in names]
    if doc:
        raw=[doc_grade(a,ref['labels']) for a in pred]
        result=dict(score=[v['anls'] for v in raw],strict=[v['strict_anls'] for v in raw],
                    exact=[v['correct'] for v in raw])
    else:
        raw=[chart_grade(ref,a) for a in pred]
        result=dict(score=[v['correct'] for v in raw],exact=[v['strict'] for v in raw])
    result['cap']=[int(outputs[k]['capped']) for k in names]
    return result

def columns(reader):
    if reader=='early':
        return list(NAMES)+['plainD','plainE','plainV','hist','Vorig','Dense']
    if reader=='stable':
        return list(STABLE)+['Dense']+['raw_'+name for name in SITES]
    if reader=='cut':
        return list(POL)+['raw','raw_D','raw_E']
    raise KeyError(reader)

def early(z,reference,w,n):
    scores=[t['weights'] for t in z]
    plans=[policy(v,w[::1-2*i],n) for i,v in enumerate(scores)]
    answers=[]
    for f,(q,p,old) in enumerate(zip(z,plans,reference['results'],strict=True)):
        assert q['flip']==old['flip']==f
        assert p==q['policy'] and p['original']==old['masks']['native']
        assert q['user']==old['user'] and q['row']==reference['row']
        rules=recipe(n,p['quota'],plans[1-f]['quota'])
        assert q['grid']==[list(t) for t in rules]
        assert q['check']['verified']==2*q['check']['layers']
        row={**q['answers'],**dict(zip(('plainD','plainE','plainV'),q['original'],strict=True))}
        a=old['answers']
        answers.append(dict(row,hist=a['native'],Vorig=a['balanced'],Dense=a['dense']))
    return answers,{COND:compare(*scores)}

def remaining(z,reference,w,n,reader,doc):
    runs=z['runs']
    scores=[t['scores'] for t in runs]
    labels=LABELS if reader=='cut' else (COND,)
    if reader=='cut':
        plans=paired(scores,n)
        geom={k:compare(*(v[k] for v in scores)) for k in labels}
    else:
        plans=paired_plan(scores,w,n)
        geom={COND:compare(*scores)}
    outputs=[]
    for f,(q,p) in enumerate(zip(runs,plans,strict=True)):
        assert f==q['flip'] and q['plan']==p
        if not doc or f==0:
            expected=reference['direct' if doc else 'results']
            expected=expected if doc else expected[f]['masks']
            raw=scores[f][COND] if reader=='cut' else scores[f]
            assert expected['native']==sorted(sorted(range(2*n),key=raw.__getitem__,reverse=True)[:n])
        if reader=='cut':
            outputs.append(dict(q['main'],**q['ordinary']))
        else:
            assert q['checks']['verified']==2*q['checks']['layers']
            a=dict(zip(('raw_'+k for k in SITES),q['ordinary'],strict=True))
            outputs.append(dict(q['main'],Dense=q['dense'],**a))
    return outputs,geom

def generate(root,key,cache=None):
    if key not in KEYS:
        raise KeyError(key)
    for t in plan([key]):
        checked(t,root)
    spec=read(root/key/'spec.json')
    src=spec['source']
    doc=src.startswith('mpp')
    reader='early' if key.startswith('ob') else 'cut' if key.startswith('b2') else 'stable'
    names=columns(reader)
    if doc:
        idx=root/'mp_data/index.json'
        assert digest(idx)==read(root/src/'spec.json')['index']
        blocks=selection(read(idx)['rows'],False,0,0)
    else:
        chart=cases(cache if cache is not None else root/'cache/snapshots','test',0,0)
        blocks=[dict(key=k,hw=hw,galleries=[dict(items=items)]) for k,hw,items in chart]
    assert len(blocks)==spec['blocks']==(173 if doc else 399)
    examples=[]
    group={uid:i for i,uid in enumerate(sorted(b['key'] for b in blocks))}
    assert len(group)==len(blocks)
    for i,b in enumerate(blocks):
        parent=item(root,src,i)
        orig=read(parent)
        run=read(item(root,key,i))
        assert run['parent']==digest(parent)
        assert b['key']==run['key']==orig['key']
        n=H*W if doc else math.prod(b['hw'])
        galleries=orig['galleries'] if doc else [orig]
        fresh=run['galleries'] if reader!='early' else [[run['reads'][:2],run['reads'][2:]]]
        for j,(source,r,res) in enumerate(zip(b['galleries'],galleries,fresh,strict=True)):
            if doc:
                assert r['pages']==source['pages']
                w=r['metadata']['weights']
            else:
                w=r['weights']
            for it,(x,y,z) in enumerate(zip(source['items'],r['questions'],res,strict=True)):
                if doc:
                    assert x['qid']==y['qid'] and x['qsha']==y['question_sha']
                    d=x['page']
                    clean=int(not z['flagged'])
                else:
                    assert x.row==y['row'] and it==y['source']
                    d=it
                    clean=int(not flagged(x.question))
                if reader=='early':
                    answers,geo=early(z,y,w,n)
                else:
                    assert z['qid']==(x['qid'] if doc else x.row)
                    assert z['question_sha']==(x['qsha'] if doc else sha256(x.question.encode()).hexdigest())
                    answers,geo=remaining(z,y,w,n,reader,doc)
                grades=[mark(a,x,doc,names) for a in answers]
                assert len(grades)==2
                examples.append(dict(group=group[b['key']],gallery=j,iteration=it,source=d,n=n,
                                     unmarked=clean,grades=grades,overlaps=geo))
    examples.sort(key=lambda v:(v['group'],v['gallery'],v['iteration']))
    assert len(examples)==(834 if doc else 798)
    return dict(name=key,reader=reader,corpus='pages' if doc else 'charts',
                groups=len(group),columns=names,examples=examples)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='+',choices=KEYS)
    parser.add_argument('--work',type=Path,default=Path('work'))
    parser.add_argument('--require-identical',action='store_true')
    a=parser.parse_args()
    os.umask(0o077)
    check_modules()
    for key in a.keys:
        obj=generate(a.work,key)
        dst=a.work/'graded'/'orders'/(key+'.json.gz')
        store_grade(obj,dst)
        print(key,len(obj['examples']),'questions graded for both displays')
        ref=DATA/dst.name
        if ref.is_file():
            x=json.loads(gzip.decompress(ref.read_bytes()))
            print('Matches archived record',x==obj)
            if a.require_identical and x!=obj:
                raise ValueError('changed order decisions or outcomes')
        elif a.require_identical:
            raise FileNotFoundError(ref)

if __name__=='__main__':
    main()
