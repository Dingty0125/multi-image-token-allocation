"""Review the completed development block before launching a full expansion run."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from .growth import generate
from .score import amount,inventory,read,item


def examine(tally, block, target, expect_direct=False):
    anchors=block['anchors']
    vals=block['outputs']
    def status(x):
        return (x['pred']==target,amount(x['pred'])==amount(target),
                x['pred'].strip().casefold()==target.strip().casefold())
    def compare(mode,x,y):
        tally[mode+'_checked']+=1
        tally[mode+'_pred']+=int(x['pred']!=y['pred'])
        tally[mode+'_length']+=int(x['generated']!=y['generated'])
        _,sx,ex=status(x)
        _,sy,ey=status(y)
        tally[mode+'_score']+=int(sx!=sy)
        tally[mode+'_exact']+=int(ex!=ey)
        if mode!='direct':
            for field in ('tokens','gaps'):
                tally[mode+'_'+field]+=int(x[field]!=y[field])
    for key in ('single','mirror','reverse'):
        control=anchors[key] if key=='single' else anchors[key]['answers']
        if key=='reverse':
            control=control[::-1]
        for x,y in zip(vals,control,strict=True):
            compare(key,x,y)
        tally[key+'_max_abs']=max(tally[key+'_max_abs'],max(anchors[key+'_max_abs']))
    if ('direct' in anchors)!=expect_direct:
        raise ValueError('missing or unexpected direct control')
    if expect_direct:
        cosine=anchors['cos']
        if len(cosine)!=3 or any(not math.isfinite(v) or abs(v)>=1.01 for v in cosine):
            raise ValueError('invalid cosine')
        tally['direct_min_cos']=min(tally.get('direct_min_cos',1.01),min(cosine))
        tally['direct_cos_review']+=sum(x<=0.99 for x in cosine)
        for i,(answer,same) in enumerate(zip(anchors['direct'],anchors['top'],strict=True)):
            compare('direct',vals[3*i],answer)
            tally['direct_top_drift']+=int(not same)


def check(work,key):
    src=generate(work,key,smoke=True)
    assert len(src['examples'])==8
    pair=inventory(work,'cord','dev')[0][0][1]
    data=read(item(work,key,0))
    t=Counter()
    for gallery in data['galleries']:
        for level in gallery['levels']:
            for j,ans in enumerate(level['answers']):
                ref=pair[(j//2)^(j%2)]['totals'][0]
                examine(t,ans,ref,level['k']==384)
                if 'restricted' in ans:
                    examine(t,ans['restricted'],ref)
    assert t['direct_checked']==24
    assert all(t[x+'_checked']==288 for x in ('single','mirror','reverse'))
    return dict(key=key,**t)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=['growsm3','growsm7'])
    p.add_argument('--work',type=Path,default=Path('work'))
    a=p.parse_args()
    summary=check(a.work,a.key)
    print(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False))
    if summary['direct_cos_review']:
        raise SystemExit('Inspect the direct-control discrepancy before proceeding.')
