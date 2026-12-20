"""Rebuild the measured cases and finite comparison certificates."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from . import receipt_rates as rates, layouts, strength, success_margins as g
from . import recovery


def take(model):
    key='rktrain'+model
    old=rates.read(rates.DATA/(key+'.json.gz'))
    new=strength.read(strength.DATA/('skytrain'+model+'.json.gz'))
    align=layouts.aligned(old,new)
    for grade in ('score','exact'):
        for repeat,data in enumerate([old,new]):
            for level in ('f1','n1','n4'):
                rows=[]
                for e in data['examples']:
                    cols=[align[level+'.'+('B' if k=='B' else k+'14.'+str(e['slot']))][repeat] for k in 'BMCO']
                    assert len(set(cols))==4
                    rows.append(tuple(int(e[grade][c]) for c in cols))
                assert len(rows)==1488
                yield grade,('original','repeat_any')[repeat],level,rows


@lru_cache(None)
def group(t):
    return g.solve(t,2)


def bounds(res):
    return {k:[a for a,b in t] for k,t in res.items()}


def report(rows,reference):
    t=g.counts(rows)
    expected=tuple(reference['strata'][k]['pattern'][s] for k in recovery.LINES for s in recovery.LABELS)
    assert t==expected
    x=tuple(g.counts(rows[i:i+8]) for i in range(0,1488,8))
    assert tuple(map(sum,zip(*x)))==t
    grouped=[group(v) for v in x]
    answers={label:g.solve(t,k) for k,label in enumerate(('scores','paired','triples'),1)}
    answers['groups']={k:[[sum(s[k][j][0] for s in grouped),[s[k][j][1] for s in grouped]]
                          for j in (0,1)] for k in g.NAMES}
    observed=dict(zip(g.NAMES,g.targets(t)))
    ranges={k:bounds(v) for k,v in answers.items()}
    for metric in g.NAMES:
        for tag in ('groups','triples'):
            a,b,c=[ranges[k][metric] for k in ('scores','paired',tag)]
            assert a[0]<=b[0]<=c[0]<=observed[metric]<=c[1]<=b[1]<=a[1]
    summary=dict(input=t,observed=observed,overall=reference['net'],ranges=ranges)
    return summary,dict(input=x,proofs=answers)


def make(ref=None):
    table,certificates={},{}
    for model in ('3','7'):
        reference=recovery.make(model) if ref is None else ref[model]
        for grade,execution,level,rows in take(model):
            tag='.'.join((model,grade,execution,level))
            schedule,width={'f1':('fixed','96'),'n1':('native','96'),'n4':('fixed','384')}[level]
            z=reference[grade][schedule][execution]['endpoints'][width]
            if level=='n4':assert z==reference[grade]['native'][execution]['endpoints'][width]
            table[tag],certificates[tag]=report(rows,z)
    assert len(table)==24
    return table,certificates


if __name__=='__main__':
    if not __debug__:raise ValueError('checks required')
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--certificates',action='store_true')
    print(json.dumps(make()[int(parser.parse_args().certificates)],sort_keys=True,separators=(',',':')))
