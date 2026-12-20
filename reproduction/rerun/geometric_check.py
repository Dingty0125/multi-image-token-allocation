"""List every disagreement in the eight full and 48 pruned spatial development controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
from .geometric import SMOKE, generate, inventory, read, item, score, amount, clean


def compare(summary,kind,left,right,top,cos,location,metric):
    target=(left['tokens'][0]==right['tokens'][0]) if 'tokens' in right and 'tokens' in left else None
    if target is not None:
        assert target==top
    marks=metric(left['pred']),metric(right['pred'])
    flags=dict(first=not top,text=left['pred']!=right['pred'],
               value=marks[0][0]!=marks[1][0],grade=marks[0][1]!=marks[1][1],
               exact=marks[0][2]!=marks[1][2],length=left['generated']!=right['generated'])
    grp=summary[kind]
    grp['comparisons']+=1
    grp['min_cosine']=min(grp.get('min_cosine',1.01),cos)
    for k,v in flags.items():grp[k]+=int(v)
    if any(flags.values()):
        summary['exceptions'].append(dict(check=kind,row=location,changed=[k for k,v in flags.items() if v]))


def audit(work,key):
    grades=generate(work,key,smoke=True)
    data=read(item(work,key,0))
    spec=read(work/key/'spec.json')
    source=spec['dataset']
    uid,labels=inventory(work,source,'dev')[0][0]
    assert uid==data['key'] and grades['groups']==1
    out=dict(full=Counter(),pruned=Counter(),exceptions=[],name=key)
    out['flipped_image_drift']=int(data['views'][0]['info']['visual']!=data['views'][1]['info']['visual'][::-1])
    out['preview_misses']=sum(x['slot']!=x['annotated'] for x in grades['examples'])
    for display,view in enumerate(data['views']):
        for j,row in enumerate(view['answers']):
            def metric(pred):
                ground=labels[(j//2)^(j%2)]
                g=score(source,pred,ground)
                value=amount(pred) if source=='cord' else clean(pred)
                return value,g['correct'],g['strict']
            trace=row['official']
            full=row['full']['answers'][0]
            direct=dict(trace['pred'],tokens=trace['generated'],generated=len(trace['generated']))
            compare(out,'full',full,direct,trace['top1'],trace['cos'],[display,j],metric)
            out['full']['trace']+=int(not trace['same'])
            out['full']['vision']+=int(not trace['exact_vision'])
            for levels,config in zip(row['levels'],spec['settings']['levels'],strict=True):
                z=levels['anchors']
                ids=config['schedule']['anchors']
                assert ids==[0,3,6] and levels['outputs']==z['reverse']['answers'][::-1]
                for idx,d,top,sim in zip(ids,z['direct']['answers'],z['top'],z['cos'],strict=True):
                    compare(out,'pruned',levels['outputs'][idx],d,top,sim,[display,j,config['k'],idx],metric)
    assert out['full']['comparisons']==8 and out['pruned']['comparisons']==48
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=SMOKE)
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    print(json.dumps(audit(args.work,args.key),indent=2,allow_nan=False))
