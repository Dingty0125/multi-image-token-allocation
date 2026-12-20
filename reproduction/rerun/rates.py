"""Rescore independent four-rate runs and compare them with the compressed replay."""
import argparse
import os
from pathlib import Path
from analysis import rates
from .score import (plan,checked,read,item,digest,inventory,selection,doc_choice,
                    request_choice,request,amount,clean,score,grade,store_grade)
from fraction_design import planner,schedule,widths

KEYS = tuple('k'+d+'eval'+m for d in 'hcd' for m in '37')

def get_questions(root,src,names,i,det):
    if src=='mp':
        for q,g in zip(det['galleries'],names,strict=True):
            assert q['pages']==g['pages']
            fixed = []
            for x,t in zip(q['questions'],g['items'],strict=True):
                assert x['qid']==t['qid'] and x['question_sha']==t['qsha']
                fixed.append((x['qid'],doc_choice(x),t['page'],t['labels']))
            yield fixed
    else:
        for f,display in enumerate(det['orders']):
            assert f==display['flip']
            fixed=[]
            for j in range(4):
                a,b=divmod(j,2)
                d=request_choice(request(src,names,a,b),display['signals'])
                fixed.append((j,d,a^b^f,names[a^b]))
            yield fixed

def record(src,settings,outputs,d,y,label):
    o=dict(slot=d,annotated=y,score=[],exact=[],changes=[],literal=[])
    plain = (lambda x:x.strip().lower()) if src=='mp' else (lambda x:x.strip().casefold())
    canonical = {'mp':plain,'cord':amount,'photo':clean}[src]
    for rate in rates.RATES:
        tag = 'native' if rate.startswith('n') else 'fixed'
        h = int(rate[1])-1
        pick = settings[h]['lookup'][tag]
        vals = outputs[h]['outputs']
        assert len(vals)==len(settings[h]['outputs'])
        indices = [pick[int(k[1]) if len(k)>1 else 0][k[0]] for k in rates.ARMS]
        preds = [vals[j]['pred'] for j in indices]
        for func,name in [(canonical,'changes'),(plain,'literal')]:
            o[name].extend(int(func(x)!=func(z)) for x,z in zip(preds[1::2],preds[2::2]))
        for p in preds:
            if src=='mp':
                v=grade(p,label)
                o['score'].append(v['anls'])
                o['exact'].append(v['correct'])
            else:
                v=score(src,p,label)
                o['score'].append(v['correct'])
                o['exact'].append(v['strict'])
    return o

def generate(root,key):
    if key not in KEYS:
        raise KeyError(key)
    for task in plan([key]):
        checked(task,root)
    spec = read(root/key/'spec.json')
    src = spec['dataset']
    parent = spec['source']
    n = 768 if src=='mp' else 384
    settings = [schedule(n,k) for k in widths(n)]
    assert settings==spec['settings']
    if src=='mp':
        clusters = selection(read(root/'mp_data/index.json')['rows'],False,0,0)
        groups = [(c['key'],c['galleries']) for c in clusters]
    else:
        groups,_,_ = inventory(root,src,'eval')
    ids = {uid:k for k,uid in enumerate(sorted(u for u,g in groups))}
    rows = []
    for i,(uid,names) in enumerate(groups):
        data = read(item(root,key,i))
        anchor = read(item(root,parent,i))
        det = read(item(root,parent[:-1]+'3',i))
        assert data['key']==anchor['key']==uid==det['key']
        assert digest(item(root,parent,i))==data['parent']
        requests = get_questions(root,src,names,i,det)
        for j,(gallery,qs) in enumerate(zip(data['galleries'],requests,strict=True)):
            weights = (anchor['galleries'][j]['metadata']['weights'] if src=='mp'
                       else anchor['weights'][::1-2*j])
            for level,a in zip(gallery['levels'],planner(weights),strict=True):
                assert level['ids']==a['ids'] and level['k']==a['k']
            answers = zip(*(r['answers'] for r in gallery['levels']),strict=True)
            for pack,(q,d,y,label) in zip(answers,qs,strict=True):
                assert len(pack)==4 and all(u['key']==q for u in pack)
                rows.append(dict(group=ids[uid],**record(src,settings,pack,d,y,label)))
    rows.sort(key=lambda t:t['group'])
    assert len(rows)==spec['questions']
    return dict(name=key,dataset=src,groups=len(groups),rates=list(rates.RATES),
                columns=list(rates.ARMS),examples=rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',choices=KEYS,nargs='+')
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    a = p.parse_args()
    os.umask(0o077)
    for key in a.keys:
        data = generate(a.work,key)
        dst = a.work/'graded'/'rates'/(key+'.json.gz')
        store_grade(data,dst)
        assert rates.read(dst)==data
        out = rates.report(data,'score')
        for t in rates.RATES:
            print(key,t,'M-C',100*out[t+'.M-C'])
        ref = rates.DATA/dst.name
        if ref.is_file():
            old = rates.read(ref)
            changes = sum(r!=s for r,s in zip(old['examples'],data['examples'],strict=True))
            print('Requests with any difference',changes)
            if a.require_identical and data!=old:
                raise RuntimeError('the newly graded records differ from the supplied data')
        elif a.require_identical:
            raise FileNotFoundError(ref)

if __name__=='__main__':
    main()
