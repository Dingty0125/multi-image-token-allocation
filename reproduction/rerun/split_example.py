"""Regenerate within-request decoder identity classes for the selected numeric example."""
import argparse,os
from pathlib import Path
from . import response_totals as base
from analysis import matched_controls as test
from .score import read,item,inventory,amount,store_grade

READER='3'
ROW=1257


def case(work,reader,row):
    assert reader in '37' and 0<=row<1488
    pairs=inventory(work,'cord','train')[0]
    index=sorted(range(len(pairs)),key=lambda i:pairs[i][0])[row//8]
    key,labels=pairs[index]
    f,j=divmod(row%8,4)
    target=(j//2)^(j%2)
    block=read(item(work,'skytrain'+reader,index))
    raw=base.raw
    driver=read(item(work,'rktrain3',index))
    assert block['key']==driver['key']==key and block['uids']==driver['uids']==[z['uid'] for z in labels]
    prompt=raw.rerun.request('cord',labels,j//2,j%2)
    slot=raw.rerun.request_choice(prompt,driver['orders'][f]['signals'])
    coords=dict(zip(test.strength.columns(),raw.rerun.indexes()[0],strict=True))
    values=[amount(labels[t]['totals'][0]) for t in (target,1-target)]
    page=block['galleries'][f]['levels']
    text=[];ids=[];marks=[];records=[]
    for k in ('f1','n4'):
        for nm in test.columns(k,slot,9):
            lvl,ix=coords[nm]
            result=page[lvl]['answers'][j]['outputs'][ix]
            raw.rerun.verify_token(result,read(work/('skytrain'+reader)/'spec.json')['eos'])
            text.append(tuple(result[a] for a in ('pred','generated','capped')))
            ids.append(tuple(result['tokens']))
            marks.append(base.classify(result['pred'],*values))
            records.append([int(result['pred'].casefold()==labels[target]['totals'][0].strip().casefold()),
                            int(result['capped']),min(result['gaps'])])
    return dict(m=model_tag(reader),row=row,marks=marks,answers=raw.classes(text),
                token_classes=raw.classes(ids),measurements=records)


def model_tag(m):
    assert m in ('3','7')
    return m+'B'


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',default=Path('work'),type=Path)
    root=p.parse_args().work
    os.umask(0o077)
    store_grade(case(root,READER,ROW),root/'graded'/'switches'/'selected-answers.json.gz')
