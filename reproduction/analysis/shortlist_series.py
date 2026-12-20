"""Depth sensitivity under the fixed physical-page convention. No new model queries."""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
import json
from . import document_reuse as doc,shortlists as study


def build(obj,panel,omit=False):
    assert panel in doc.PANELS and (not omit or panel=='external')
    table=[]
    offset=int(panel=='external')
    ties=[0]*5
    for e in obj[panel]:
        m=len(e['pixel'])
        if omit and doc.invalid(e,offset):continue
        labels=[[j-offset if doc.valid_key(j-offset,m) else None for j in y] for y in e['targets']]
        ranks=[]
        for log in e['scores']:
            order=sorted(range(m),key=lambda i:-log[i])
            ranks.append(order)
            assert order[0]==doc.choice(log)
            for k in range(1,6):
                if k<m:ties[k-1]+=int(log[order[k-1]]==log[order[k]])
        den=len(labels) if offset else obj['denominators'][e['unit']]
        table.append(dict(group=e['unit'],pages=m,denominator=den,labels=labels,rankings=ranks))
    return table,ties


def observed(table,k):
    # A direct recipient-first reading of each question under every possible supplier.
    own=other=unit=mass=F(0)
    for v in table:
        n,m=len(v['labels']),v['pages']
        short=[set(r[:k]) for r in v['rankings']]
        weight=F(1,v['denominator'])
        for i,labels in enumerate(v['labels']):
            w=weight/len(labels)
            mass+=weight
            for t in labels:
                if t is None:continue
                own+=w*int(t in short[i])
                other+=w*sum(t in r for j,r in enumerate(short) if j!=i)/(n-1)
                unit+=w*F(min(k,m),m)
    return own/mass,other/mass,unit/mass


def crosscheck(obj,panel,primary):
    offset=int(panel=='external')
    earlier,_=doc.aggregate(obj,panel,obj[panel],offset,False)
    prev=earlier['exact']
    assert all(prev[k]==v['exact'] for k,v in primary['observed'].items())
    assert prev['Z']==primary['uniform']['exact']
    cert=doc.chain_bounds(obj,panel,prev)
    for tag in ('O','J'):
        for side in ('lower','upper'):
            for new,old in [('specified','80'),('observed','observed')]:
                a=primary[tag][side][new]
                b=cert[tag][side]['limits'][old]['floor']
                assert (a is None)==(b is None)
                if a is not None:assert a['target']['exact']==b['value_exact']


def series(obj,panel,omit=False):
    table,ties=build(obj,panel,omit)
    out=[]
    last=(F(0),)*3
    for k in range(1,6):
        t=study.analyze(table,k)
        c,o,z=observed(table,k)
        assert (c,o,z)==tuple(map(F,[t['observed']['C']['exact'],t['observed']['O']['exact'],t['uniform']['exact']]))
        assert all(a>=b for a,b in zip((c,o,z),last,strict=True))
        last=c,o,z
        if k==1 and not omit:crosscheck(obj,panel,t)
        out.append(dict(**t,ties=ties[k-1]))
    return dict(displays=len(table),digest=study.digest(table),widths=out)


def report(obj):
    doc.validate(obj)
    return dict(long=series(obj,'long'),external=series(obj,'external'),
                drop_invalid=series(obj,'external',True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=doc.data.DATA)
    a=p.parse_args()
    print(json.dumps(report(doc.read(a.data)),sort_keys=True,allow_nan=False))
