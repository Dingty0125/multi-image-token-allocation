"""Derive equality classes and answer-to-answer similarities locally. Keep all strings private."""
from argparse import ArgumentParser
from pathlib import Path
import os
from .score import read,item,store_grade
from . import arrival
from .reserved import scores
from analysis import reference_inputs as data
from mp_design import lev


def norm(x):
    return x.lower().strip()


def sim(a,b):
    assert a!=b and a==norm(a) and b==norm(b)
    if not a or not b:return 0.
    s=1.-lev(a,b)/max(len(a),len(b))
    assert s<1
    return s if s>=.5 else 0.


def classify(texts,labels):
    lookup={}
    ids=[lookup.setdefault(norm(x),len(lookup)) for x in texts]
    strings=list(lookup)
    literal=[scores(labels,x)[1][0] for x in strings]
    edges=[]
    for i,x in enumerate(strings):
        for j,y in enumerate(strings[:i]):
            s=sim(x,y)
            if s>min(literal[i],literal[j]):edges.append([i,j,s])
    return dict(ids=ids,similarity=edges),strings


def verify_extension(strings,labels,entry,check):
    assert labels and all(norm(s) for s in labels)
    pairs={(i,j):v for i,j,v in entry['similarity']}
    n=0
    for i,x in enumerate(strings):
        assert x==norm(x)
        a,b=scores(labels,x)
        for j,y in enumerate(strings):
            if not y:continue
            better,wider=scores(labels+[y],x)
            if check is not None:check(labels+[y],x,better,wider)
            n+=1
            s=1. if i==j else pairs.get((max(i,j),min(i,j)),0.)
            assert better==((0.,0) if x in ('','none') else (max(a[0],s),max(a[1],int(i==j))))
            assert wider==((0.,0) if not x else (max(b[0],s),max(b[1],int(i==j))))
    return n


def generate(work,root,check=None):
    if not __debug__:raise RuntimeError('assertions required')
    page=data.page
    views,_=page.read('window',root)
    parents={m:'arweval'+m for m in data.MODELS}
    groups=None
    source=None
    for m,k in parents.items():
        obj,stats=arrival.generate(work,k,root)
        assert obj==page.known.pages.link.read(page.folder(root,k)) and stats['calls']==7616
        _,g,_,refs=arrival.layout.link_panel(work,k)
        if groups is None:groups,source=g,refs
        else:assert groups==g and source==refs
    assert len(groups)==119
    items=[]
    count=0
    seen=set()
    references=0
    for j,group in enumerate(groups):
        prior={m:read(item(work,k,j))['galleries'] for m,k in parents.items()}
        a,b=group['galleries']
        assert a['items']==b['items'] and len(a['items'])==4
        for i,q in enumerate(a['items']):
            assert q['qid'] not in seen and q==arrival.layout.d.project(refs[q['qid']])
            seen.add(q['qid'])
            labels=refs[q['qid']]['labels']
            references+=len(labels)
            texts=[]
            for d,m,k in data.KEYS:
                z=prior[m][d]['records'][i]
                assert z['question_sha']==q['qsha']
                text=z['answers'][k]['pred']
                call,=views[2*j+d]['questions'][i]['readers'][m]['calls'][k]
                before,after=scores(labels,text)
                assert before[0]==call[0] and after[0]==call[1]
                assert call[6:]==[int(norm(text)=='none'),int(not norm(text))]
                texts.append(text)
            entry,strings=classify(texts,labels)
            count+=verify_extension(strings,labels,entry,check)
            items.append(entry)
    obj=dict(version=1,calls=list(map(list,data.KEYS)),items=items,order=page.digest(views))
    meta=data.validate(obj,views)
    assert len(seen)==476 and references==752
    return obj,dict(meta=meta,reference_checks=count,source_references=references,blank_references=0)


def save(root,obj):
    dst=data.folder(root)
    store_grade(obj,dst)
    assert data.page.known.pages.link.read(dst)==obj
    return dst


if __name__=='__main__':
    os.umask(0o077)
    p=ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    a=p.parse_args()
    obj,z=generate(a.work,a.work/'graded')
    print(z,save(a.work/'graded',obj))

