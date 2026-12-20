"""Worst-case absolute counts under two realized execution layouts and frozen orientations."""
from pathlib import Path
import argparse
import gzip
import json

DATA=Path(__file__).resolve().parents[1]/'data'
CONTRASTS={'f1':{'f1':1},'n1':{'n1':1},'n4':{'n4':1},
           'n4-f1':{'n4':1,'f1':-1},'n4-n1':{'n4':1,'n1':-1}}


def _read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def terms(levels,slot):
    # Each variable denotes one binary grade. Combine repeated columns before taking bounds.
    coeff={}
    for t,c in levels.items():
        for arm,sign in [('M',1),('C',-1)]:
            name=f'{t}.{arm}14.{slot}'
            coeff[name]=coeff.get(name,0)+c*sign
    return {k:v for k,v in coeff.items() if v}


def aligned(a,b):
    assert a['name'] in ('rktrain3','rktrain7') and b['name']=='skytrain'+a['name'][-1]
    assert a['partition']==b['partition']=='train' and a['groups']==b['groups']==186
    assert len(a['examples'])==len(b['examples'])==1488
    assert len(set(b['columns']))==75 and len(set(b['overlap']))==21
    assert all(t in b['columns'] for t in b['overlap'])
    mapping={}
    for name in b['overlap']:
        lev,tag=name.split('.',1)
        old='B' if tag=='B' else tag[0]+tag[-1]
        assert tag=='B' or tag[1:4]=='14.'
        i=7*a['rates'].index(lev)+a['columns'].index(old)
        mapping[name]=(i,b['columns'].index(name))
    for r,s in zip(a['examples'],b['examples'],strict=True):
        assert all(r[k]==s[k] for k in ('slot','annotated','display','prompt','group','same_total'))
        for p,k in enumerate(b['overlap']):
            i,j=mapping[k]
            for m in ('score','exact'):
                assert (r[m][i]^s[m][j])==s['drift'][m][p]
    return mapping


def observed(r,s,addresses,field,flags):
    out={}
    for label,(i,j) in addresses.items():
        v,w=r[field][i],s[field][j]
        assert v in (0,1) and w in (0,1)
        free=flags and (r['cap'][i] or r['tie'][i] or s['cap'][j] or s['any_tie'][j])
        out[label]=(v,w,0 if free else min(v,w),1 if free else max(v,w))
    return out


def partial(cell,coeff):
    lo=hi=first=second=0
    for label,k in coeff.items():
        u,v,x,y=cell[label]
        first+=k*u
        second+=k*v
        lo+=min(k*x,k*y)
        hi+=max(k*x,k*y)
    assert lo<=min(first,second)<=max(first,second)<=hi
    return (first,second,lo,hi)


def aggregate(rows,limit):
    assert 0<=limit<=len(rows)
    original=newer=lo=hi=ref_lo=ref_hi=0
    a=[];b=[]
    for choice,ref,deltas in rows:
        old,new,x,y=deltas[choice]
        original+=old;newer+=new;lo+=x;hi+=y
        low,high=deltas[ref][2:]
        ref_lo+=low;ref_hi+=high
        a.append(min(0,deltas[1-ref][2]-low))
        b.append(max(0,deltas[1-ref][3]-high))
    outer=[ref_lo+sum(sorted(a)[:limit]),ref_hi+sum(sorted(b,reverse=True)[:limit])]
    if sum(d!=y for d,y,_ in rows)<=limit:
        assert outer[0]<=lo<=hi<=outer[1]
    return dict(previous=original,repeat=newer,selected=[lo,hi],any_at_most=outer)


def report(first,second,field='score',flags=True):
    mapping=aligned(first,second)
    pairs=list(zip(first['examples'],second['examples'],strict=True))
    m=sum(r['slot']!=r['annotated'] for r,_ in pairs)
    records=[observed(r,s,mapping,field,flags) for r,s in pairs]
    out={}
    for label,factors in CONTRASTS.items():
        signs=[terms(factors,d) for d in [0,1]]
        rows=[(r['slot'],r['annotated'],[partial(c,z) for z in signs])
              for (r,_),c in zip(pairs,records,strict=True)]
        out[label]=aggregate(rows,m)
    return dict(requests=len(records),groups=first['groups'],misses=m,flags=flags,net_counts=out)


def check(model,root=DATA):
    a=_read(root/'receipts'/f'rktrain{model}.json.gz')
    b=_read(root/'strength'/f'skytrain{model}.json.gz')
    return {field:{tag:report(a,b,field,f) for tag,f in [('layout',False),('layout_and_flags',True)]}
            for field in ('score','exact')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=int,choices=(3,7),default=3)
    p.add_argument('--data',type=Path,default=DATA)
    opts=p.parse_args()
    print(json.dumps(check(opts.model,opts.data),indent=2))


if __name__=='__main__':main()
