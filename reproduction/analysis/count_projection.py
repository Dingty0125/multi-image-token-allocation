"""Quantify hidden variance after observing all counts of paired decision vectors."""
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction as F
from math import sqrt
from pathlib import Path
import json
from . import pairing_range as group, arrival_inputs as data, arrival_stats as stats
from .choice_counts import split
from .orientation import near


def summary(items):
    assert items
    weights=[F(row['mass']) for row in items]
    total=sum(weights)
    def mean(fn):
        return sum(w*fn(row) for w,row in zip(weights,items,strict=True))/total
    values={k:mean(lambda row:row[k]) for k in ('mean','count','within','total')}
    assert values['count']+values['within']==values['total']
    result={k:float(q) for k,q in values.items()}
    v=values['total']
    result.update(fraction=float(values['within']/v) if v>0 else None,
                  galleries=len(items),enumerated=sum(q['enumerated'] for q in items),
                  classes=sum(q['classes'] for q in items))
    for k in ('count','within','total'):
        result[k+'_positive']=sum(t[k]>0 for t in items)
        result[k+'_mass']=float(mean(lambda row:row[k]>0))
        result[k+'_rms']=sqrt(result[k])
    return result


def unit(meta,table,index):
    grades,_,_,_,long,short=table
    val=split(grades[index,...,0],long,short)
    return dict(**meta,**val)


def one(cases,cell,index):
    units=[]
    by_size=defaultdict(list)
    for meta,tables in cases:
        if meta['n']<2:continue
        row=unit(meta,tables[cell],index)
        units.append(row)
        by_size[str(meta['n'])].append(row)
    result=summary(units)
    result['sizes']={s:summary(items) for s,items in by_size.items()}
    result['values']=[{k:float(v) if isinstance(v,F) else v for k,v in row.items()} for row in units]
    return result


def report(panel,galleries):
    _,plan=stats.cohort(panel,galleries)
    inputs=group.cases(panel,galleries)
    all_grades={}
    for i,name in enumerate(stats.METRICS):
        tab=all_grades[name]={cell:one(inputs,cell,i) for cell in group.CELLS}
        assert len({(v['galleries'],v['enumerated'],v['classes']) for v in tab.values()})==1
        assert all(len(v['values'])==(119 if panel=='window' else data.EXPECTED[panel][4]) for v in tab.values())
    return dict(panel=panel,design=plan,primary=stats.METRICS[0],panels=all_grades)


def reconcile(out,probe,envelope):
    """Check absolute level, both variance routes and every eligible gallery before reporting."""
    assert out['panel']==probe['panel']==envelope['panel']
    assert out['design']==probe['design']==envelope['design']
    assert set(out['panels'])==set(probe['panels'])==set(envelope['panels'])==set(stats.METRICS)
    for name,tab in out['panels'].items():
        for cell,v in tab.items():
            p=probe['panels'][name][cell]
            r=envelope['panels'][name]
            near(v['total'],p['variance'])
            near(v['mean'],r['eligible'][cell]['uniform'])
            near(v['total_mass'],1-p['zero_mass'])
            switches={tuple(q['galleries']):q for q in p['galleries']}
            schedules={tuple(q['galleries']):q for q in r['schedules'][cell] if q['n']>=2}
            for row in v['values']:
                key=tuple(row['galleries'])
                match=schedules.pop(key)
                assert all(match[k]==row[k] for k in ('group','n','mass'))
                near(row['mean'],match['levels']['uniform'])
                assert (row['total']==0)==(match['levels']['width']==0)
                if row['n']>=4:
                    prior=switches.pop(key)
                    assert prior['zero']==(row['total']==0)
                    assert row['total']==prior['variance']
                else:assert row['total']==0
            assert not switches and not schedules
    return True


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('panel',choices=data.EXPECTED)
    parser.add_argument('--data',type=Path,default=data.DATA)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    out=json.dumps(report(args.panel,data.read(args.panel,args.data)[0]),allow_nan=False)
    if args.out:
        with args.out.open('x') as f:f.write(out+'\n')
    else:print(out)
