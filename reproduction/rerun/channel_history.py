"""Cross-check the 24 native diagonal controls per reader against the earlier location checks."""
from argparse import ArgumentParser
from pathlib import Path
import json
from . import channels as ch,locations
from .score import read,item,digest,plan,checked
from .balanced_compare import mark


def compare(out,ref,groups,labels,verify=None):
    rows=[]
    for i,(cur,old,g) in enumerate(zip(out['galleries'],ref['galleries'],groups[0]['galleries'],strict=True)):
        assert cur['metadata']==old['metadata']
        assert all(cur['mask'][k]==old['mask'][k] for k in ch.data.NATIVE)
        for j,(v,w,q) in enumerate(zip(cur['records'],old['records'],g['items'],strict=True)):
            assert set(v['prompt'])=={'question_sha','raw','words','encoded','user_sha','user_count',
                                      'input_sha','ids_sha','pack'}
            assert v['prompt'].items()<=w.items() and v['prompt']['question_sha']==q['qsha']
            assert bool(set(q['pages'])&set(g['pages']))==(j==0)
            for k,col in zip(ch.data.NATIVE,ch.data.DIAG,strict=True):
                assert v['shapes'][k]==w['shapes'][k]
                native=v['native'][k]
                assert native==w['answers'][k]
                split=v['answers'][col]
                # Development strings on unrelated pages test metric consistency only.
                gold=labels[q['qid']]['labels']
                a,b=(mark(t,gold,verify) for t in (native,split))
                rows.append(dict(display=i,prompt=j,action=k,off_document=bool(j),native=a,split=b,
                                 changes=ch.drift(split,native),cosine=v['diagnostics'][k]['cosine']))
    assert len(rows)==24 and sum(r['off_document'] for r in rows)==18
    return rows


def report(work,m,verify=None):
    assert __debug__ and m in ('3','7')
    k='chsm'+m
    ref='plsm'+m
    for task in plan([ref]):checked(task,work)
    _,audit=locations.generate(work,ref,work/'graded')
    locations.gate(audit)
    _,audit=ch.generate(work,k,work/'graded')
    ch.gate(audit)
    _,groups,labels=ch.check.setup(work,k)
    a,b=[item(work,j,0) for j in (k,ref)]
    x,y=read(a),read(b)
    assert (x['key'],x['order'])==(y['key'],y['order'])
    rows=compare(x,y,groups,labels,verify)
    changes={name:sum(r['changes'][i] for r in rows) for i,name in enumerate(ch.data.CHANGES)}
    assert all(changes[n]==audit['counters']['anchor_'+n] for n in changes)
    for i,name in enumerate(('score','literal')):
        for direction in (-1,1):
            changes[name+str(direction)]=sum((r['split'][i]-r['native'][i])*direction>0 for r in rows)
    return dict(reader=m,parent=digest(b),data=digest(a),changes=changes,rows=rows)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--work',default=Path('work'),type=Path)
    w=p.parse_args().work
    print(json.dumps([report(w,m) for m in '37'],allow_nan=False))
