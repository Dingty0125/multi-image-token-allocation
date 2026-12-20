"""Separate changes in parsed predictions and changes in binary accuracy in the development checks."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
from .native_check import check, labels
from .score import amount, read, score


def summarize(work,key):
    assert key in ('skysm3','skysm7')
    reference=check(work,key)
    if key=='skysm3':
        reference={'default':reference}
    spec=read(work/key/'spec.json')
    data=read(work/key/'0000.json')
    uid,items=labels(work,'cord')
    assert uid==data['key']
    out={}
    for mode,record in reference.items():
        counts=Counter()
        for view,panel in zip(data['galleries'],items,strict=True):
            for level,recipe in zip(view['levels'],spec['settings'],strict=True):
                for entry,(j,item) in zip(level['answers'],panel,strict=True):
                    assert j==entry['key']
                    source=entry['anchors']
                    if mode=='default' and key=='skysm7':
                        source=source['default']
                    direct=source.get('direct',source.get('answers'))
                    for idx,other in zip(recipe['anchors'],direct,strict=True):
                        x,y=entry['outputs'][idx]['pred'],other['pred']
                        a,b=amount(x),amount(y)
                        sx,sy=(score('cord',z,item) for z in (x,y))
                        counts['controls']+=1
                        counts['strings']+=int(x!=y)
                        counts['parsed_value_changed']+=int(a!=b)
                        counts['parse_status_changed']+=int((a is None)!=(b is None))
                        counts['primary_changed']+=int(sx['correct']!=sy['correct'])
                        counts['exact_changed']+=int(sx['strict']!=sy['strict'])
                        assert a!=b or sx['correct']==sy['correct']
        for k in ('controls','strings','primary_changed','exact_changed'):
            assert counts[k]==record[k]
        assert counts['controls']==144
        assert counts['strings']>=counts['parsed_value_changed']>=counts['primary_changed']
        out[mode]=dict(counts)
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('key',choices=('skysm3','skysm7'))
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    print(json.dumps(summarize(args.work,args.key),sort_keys=True))
