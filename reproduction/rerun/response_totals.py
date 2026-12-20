"""For each request, identify matches to its requested and alternative numeric totals."""
from argparse import ArgumentParser
from pathlib import Path
import os
from .score import amount,inventory,read,item,store_grade
from . import answer_classes as raw


def classify(text,requested,other):
    value=amount(text)
    assert requested is not None and other is not None
    return int(value==requested)+2*int(value==other)


def build(root,m):
    classes=raw.build(root,m)
    old='rktrain'+m
    new='skytrain'+m
    pairs=inventory(root,'cord','train')[0]
    assert len(pairs)==len(dict(pairs))==186
    later,first=raw.rerun.indexes()
    order=[dict(zip(keys,loc,strict=True)) for keys,loc in
           [(raw.src.strength.overlap(),first),(raw.src.strength.columns(),later)]]
    data=[]
    for key,index in sorted((k,i) for i,(k,_) in enumerate(pairs)):
        labels=pairs[index][1]
        totals=[amount(q['totals'][0]) for q in labels]
        sheets=[read(item(root,k,index)) for k in (old,new)]
        assert all(s['key']==key and s['uids']==[q['uid'] for q in labels] for s in sheets)
        detector=read(item(root,'rktrain3',index))
        for flip in range(2):
            for j in range(4):
                a,b=divmod(j,2)
                target=a^b
                text=raw.rerun.request('cord',labels,a,b)
                slot=raw.rerun.request_choice(text,detector['orders'][flip]['signals'])
                names=[k+'.'+(q if q=='B' else q+'14.'+str(slot)) for k in classes['order'] for q in 'BMCO']
                marks=[];visible=[]
                for sheet,coords in zip(sheets,order,strict=True):
                    sizes=sheet['galleries'][flip]['levels']
                    for nm in names:
                        lvl,idx=coords[nm]
                        answer=sizes[lvl]['answers'][j]['outputs'][idx]
                        marks.append(classify(answer['pred'],totals[target],totals[1-target]))
                        visible.append(tuple(answer[x] for x in ('pred','generated','capped')))
                assert raw.classes(visible)==classes['labels'][len(data)][0]
                data.append(marks)
    assert len(data)==1488
    return dict(reader=m,order=classes['order'],arms='BMCO',membership=data)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--work',default=Path('work'),type=Path)
    work=p.parse_args().work
    os.umask(0o077)
    for m in '37':
        store_grade(build(work,m),work/'graded'/'switches'/('totals'+m+'.json.gz'))
