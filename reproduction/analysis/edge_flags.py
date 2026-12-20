"""Distinguish whole-request flags from flags in the comparisons that were screened in."""
import argparse
from collections import Counter
from itertools import product
import json
from . import edges

FLAGS=('tie','cap','drift_single','grade_drift_single','drift_plain','grade_drift_plain',
       'drift_again','drift_reverse','grade_drift_again','grade_drift_reverse')
BASE=tuple((a,0) for a in edges.ARMS)
ALL=tuple(product(edges.ARMS,range(3)))


def problems(z,metric,locations):
    failed=set()
    for a,i in set(locations):
        y=z['batch'][a][i]
        for mode in ('batch','single','again','reverse','plain'):
            if a not in z[mode]:continue
            x=z[mode][a][i]
            if x[3]:failed.add('cap')
            if x[4]==0:failed.add('tie')
            if x[0]!=y[0]:failed.add('drift_'+mode)
            if x[metric]!=y[metric]:failed.add('grade_drift_'+mode)
    assert failed<=set(FLAGS)
    return failed


def matching(z,metric):
    x=z['batch']
    sign=edges.sign
    base=sign(x['M'][0][metric]-x['C'][0][metric])
    for i,j in edges.PAIRS[1:]:
        if x['B'][i][0]!=x['B'][0][0] or x['O'][j][0]!=x['O'][0][0]:continue
        if sign(x['M'][i][metric]-x['C'][j][metric])==base:continue
        yield BASE+(('B',i),('M',i),('O',j),('C',j))


def failure(z,metric):
    pairs=list(matching(z,metric))
    assert bool(pairs)==bool(edges.stats(z,metric,'batch')['base'])
    if not pairs:return
    assert z['single']
    faults=[problems(z,metric,pair) for pair in pairs]
    assert all(faults)==(not edges.stats(z,metric,'stable')['base'])
    if not all(faults):return
    some=set.union(*faults)
    every=set.intersection(*faults)
    all_rows=problems(z,metric,ALL)
    assert every<=some<=all_rows
    return dict(request=all_rows,some=some,every=every),len(faults)


def details(data,metric):
    counts={k:Counter() for k in ('request','some','every')}
    total=pairs=0
    for z in data['rows']:
        out=failure(z,metric)
        if out is None:continue
        groups,n=out
        total+=1
        pairs+=n
        for col,flags in groups.items():counts[col].update(flags)
    stats=edges.stability(data['rows'],metric)
    assert total==stats.get('unconfirmed_base',0)
    for key in FLAGS:assert counts['request'][key]==stats.get('unconfirmed_'+key,0)
    return dict(requests=total,comparisons=pairs,
                flags={k:{t:counts[t][k] for t in counts} for k in FLAGS})


def report(data):
    assert not data['pending'] and not data['smoke']
    held_out=Counter(z['group'] for z in data['rows'] if z['selected_example'])
    return dict(name=data['name'],selected_groups=dict(held_out),
                primary=details(data,1),literal=details(data,2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+')
    for key in p.parse_args().keys:
        print(json.dumps(report(edges.load(edges.DATA/(key+'.json.gz'))),indent=2))
