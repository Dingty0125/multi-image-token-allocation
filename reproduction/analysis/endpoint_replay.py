"""Test endpoint and all-rate transitions on a fixed outcome-selected subset."""
import argparse
import json
from collections import Counter
from pathlib import Path
from .neighbor import load,validate,DATA

RATES=('n1','n2','n3','n4','f1','f2','f3')
CRITERIA=('opposed','same_direction','persistent','both_scales','same_native','same_all',
          'endpoint_robust','persistent_robust','all_robust','strict_native','strict_all')


def assess(cells):
    assert set(cells)==set(RATES)
    signs={}
    improves={}
    for t,row in cells.items():
        assert set(row)==set('BMOC')
        for v in row.values():validate(v['now'])
        signs[t]=row['M']['now'][1]-row['C']['now'][1]
        improves[t]=row['O']['now'][1]-row['B']['now'][1]==1
    def stable(indices):
        return all(len({cells[k][u]['now'][0] for k in indices})==1 for u in 'BO')
    def clean(indices,direct):
        flags=[]
        for k in indices:
            for arm,r in cells[k].items():
                flags.extend([r['archived'],not r['now'][3],r['now'][5]>0])
                if k.startswith('n') and arm in 'BO':
                    z=r['direct']
                    validate(z)
                    if direct:flags.extend([z[0]==r['now'][0],not z[3],z[5]>0])
        return all(flags)
    native=RATES[:4]
    first=cells['n1']
    old=first['M']['old']-first['C']['old']
    assert old in (-1,1)
    assert old==cells['n4']['C']['old']-cells['n4']['M']['old']
    assert all(cells[k]['O']['old']-cells[k]['B']['old']==1 for k in ('n1','n4'))
    opposite=improves['n1'] and improves['n4'] and signs['n1']*signs['n4']==-1
    same=opposite and signs['n1']==old
    persistent=same and all(improves[t] for t in native)
    both=persistent and all(improves.values()) and signs['f1']==signs['n1']
    hard_native=persistent and clean(native,True)
    hard_full=both and clean(RATES,True)
    result=dict(opposed=opposite,same_direction=same,persistent=persistent,both_scales=both,
                same_native=persistent and stable(native),same_all=both and stable(RATES),
                endpoint_robust=same and clean(('n1','n4'),True),
                persistent_robust=hard_native,all_robust=hard_full,
                strict_native=hard_native and stable(native),strict_all=hard_full and stable(RATES))
    return {k:int(v) for k,v in result.items()}


def report(obj):
    rows=obj['examples']
    assert len(rows)==(1 if obj['smoke'] else 16)
    assert obj['outcome_informed']
    results=[assess(row['cells']) for row in rows]
    summary={}
    for name in CRITERIA:
        ids=[i for i,row in enumerate(results) if row[name]]
        summary[name]=dict(requests=len(ids),galleries=len({rows[i]['group'] for i in ids}),indices=ids)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA.parent/'flips3.json.gz')
    print(json.dumps(report(load(p.parse_args().data)),indent=2))
