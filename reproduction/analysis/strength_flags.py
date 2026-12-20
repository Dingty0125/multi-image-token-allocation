"""Separate directional evidence on recorded grades, flag sensitivity and simulation precision."""
import argparse
import json
from . import finite_controls,strength


def table(main,finite):
    out = dict(all=0,supported=0,fragile=0,families={})
    for metric in ('score','exact'):
        for family,n,record in [('primary',20,main[metric]['primary']),
                                ('secondary',27,main[metric]['secondary']),
                                ('finite',30,finite[metric]['joint'])]:
            records = {}
            assert len(record['scores'])==n
            for k,row in record['scores'].items():
                if family=='finite':
                    x,y = row['flag_min'],row['flag_max']
                else:
                    x,y = row['bounds']['cap_or_any_tie']
                a,b = int(round(1488*x)),int(round(1488*y))
                assert abs(a-1488*x)<1.e-9 and abs(b-1488*y)<1.e-9
                assert x<=row['est']+1.e-12 and row['est']<=y+1.e-12
                up,down = row.get('sim_lo',0)>0,row.get('sim_hi',0)<0
                if up or down:
                    records[k] = dict(direction='positive' if up else 'negative',
                                      range=[a,b],fragile=a<=0<=b)
            changes = sum(int(z['fragile']) for z in records.values())
            out['families'][metric+'.'+family] = dict(size=n,supported=len(records),
                                                      fragile=changes,rows=records)
            out['all'] += n
            out['supported'] += len(records)
            out['fragile'] += changes
    return out


def report(model):
    (src,), = finite_controls.sources(model)
    full = strength.report(src,permutations=False)
    return table(full,{g:finite_controls.family(g,model) for g in ('score','exact')})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=int,choices=(3,7),required=True)
    print(json.dumps(report(p.parse_args().model),allow_nan=False))

