"""Audit order effects from repeated grades and source-local intersection counts."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import fmean
from controls.turnover import by_slot,metrics

DATA=Path(__file__).resolve().parents[1]/'data'/'orders'
EARLY=('gap.O-B','gap.O-C','gap.M-B','gap.C-B','gap.O-M','gap.M-C','first.C-O','second.C-O',
       'avg.C-O','both.C-O','gap.O-SD','avg.SD-O')
GAPS={'stable':('O','C','W','O-C','O-W','M-B','B','I','IM','Dense'),
      'cut':('O','C','W','B','M','O-C','O-W','M-B','O-M','C-B')}
DELTA={'stable':('C-O','S-O','B-O','I-O','I-B','IM-I','I-V'),
       'cut':('C-O','S-O','B-O','M-B','W-O')}
GEOM=('D','F','E','R','gap','equal','low','high','nested')
SCALED={'D','F','E','R','RA','RB','maxR','gap','equal','low','high','ranking','quantity'}
HEADINGS=('first','second','gap','avg','both','original','reverse')
MAIN={'early':'L0.conditional','cut':'L1.final','stable':'L0.conditional'}

def family(reader):
    if reader=='early':
        return EARLY
    return (tuple('gap.'+v for v in GAPS[reader])
           +tuple(s+'.'+v for s in ('avg','both') for v in DELTA[reader]))

def read(path):
    obj=json.loads(gzip.decompress(path.read_bytes()))
    rows=obj['examples']
    assert obj['groups']==len({r['group'] for r in rows})
    if obj['corpus']=='pages':
        assert len(rows)==834 and obj['groups']==173
    else:
        assert obj['corpus']=='charts' and len(rows)==798 and obj['groups']==399
    assert len(set(obj['columns']))==len(obj['columns'])>0
    assert set(r['group'] for r in rows)==set(range(obj['groups']))
    assert len({(r['group'],r['gallery'],r['iteration']) for r in rows})==len(rows)
    for r in rows:
        assert r['source'] in (0,1) and len(r['grades'])==2
        assert MAIN[obj['reader']] in r['overlaps']
        for g in r['grades']:
            for values in g.values():
                if len(values)!=len(obj['columns']) or not all(0<=v<=1 for v in values):
                    raise ValueError('invalid grade length or range')
    return obj

def row_values(obj,r,field):
    d=r['source']
    out={}
    forward,backward=[v[field] for v in r['grades']]
    for k,x,y in zip(obj['columns'],forward,backward,strict=True):
        a,b=(x,y) if d==0 else (y,x)
        for head,v in zip(HEADINGS,(a,b,b-a,(a+b)/2,min(a,b),x,y),strict=True):
            out[head+'.'+k]=v
    for name in family(obj['reader']):
        if '-' in name:
            a,b=name.split('-')
            out[name]=out[a]-out[a.split('.')[0]+'.'+b]
    return out

def grouped(obj,vals):
    records=[[] for _ in range(obj['groups'])]
    for r,v in zip(obj['examples'],vals,strict=True):
        records[r['group']].append(v)
    if any(not z for z in records):
        raise ValueError('empty component')
    return {t:[fmean(v[t] for v in block) for block in records] for t in records[0][0]}

def scores(obj,field='score'):
    return grouped(obj,(row_values(obj,r,field) for r in obj['examples']))

def aggregate(table):
    return {k:fmean(col) for k,col in table.items()}

def shape(obj,method=None):
    method=MAIN[obj['reader']] if method is None else method
    rows=obj['examples']
    values=[metrics(r['n'],r['overlaps'][method]) for r in rows]
    scaled=[{k:(x/v['K'] if k in SCALED else x) for k,x in v.items()} for v in values]
    table=grouped(obj,scaled)
    total={k:sum(v[k] for v in values) for k in values[0]}
    count=Counter()
    for r in rows:
        for s in by_slot(r['overlaps'][method]):
            k=r['n']
            count['tied' if 2*s==k else 'first' if 2*s>k else 'second']+=1
            count['clipped']+=int(s in (0,k))
    result=dict(pooled=total,first_slot_counts=dict(count),questions=len(rows),
                exact_floor=sum(v['E']==0 for v in values),
                hidden_change=sum(v['E']==0 and v['R']>0 for v in values),scores=aggregate(table))
    assert total['D']==total['E']+total['F']
    return result,table

def transition(obj,a,b,field='score'):
    """States neither, first only, second only, both. Binary outcomes only."""
    p,q=[obj['columns'].index(k) for k in (a,b)]
    table=[[0]*4 for i in range(4)]
    for r in obj['examples']:
        first,second=r['grades'][::1-2*r['source']]
        def state(i):
            x,y=first[field][i],second[field][i]
            if x not in (0,1) or y not in (0,1):
                raise ValueError('nonbinary grade in transition table')
            return int(x+2*y)
        table[state(p)][state(q)]+=1
    return table

def intervals(names,columns,flips=False,exact=False):
    import numpy as np
    from .inference import analyze_matrix
    mat=np.column_stack([columns[k] for k in names])
    return analyze_matrix(names,mat,permutations=flips,exact=exact)

def report(obj,field='score',inference=False):
    cols=scores(obj,field)
    result=dict(name=obj['name'],field=field,means=aggregate(cols),geometry={})
    if inference:
        result['inference']=intervals(family(obj['reader']),cols,True,obj['reader']=='early')
    for key in obj['examples'][0]['overlaps']:
        desc,values=shape(obj,key)
        if inference:
            desc['inference']=intervals(GEOM,values)
        result['geometry'][key]=desc
    if obj['corpus']=='charts' or field=='exact':
        result['transitions']={'O-to-'+k:transition(obj,'O',k,field)
                               for k in obj['columns'] if k!='O'}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='*')
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--json',action='store_true')
    p.add_argument('--inference',action='store_true')
    p.add_argument('--field',choices=('score','exact','strict'),default='score',
                   help='strict threshold is only defined for pages')
    a=p.parse_args()
    files=[a.data/(v+'.json.gz') for v in a.keys] or sorted(a.data.glob('*.json.gz'))
    results={}
    for path in files:
        o=read(path)
        if a.field=='strict' and o['corpus']!='pages':
            if a.keys:
                raise ValueError('use --field exact for unrelaxed chart scores')
            continue
        res=report(o,a.field,a.inference)
        results[o['name']]=res
        if a.json:
            continue
        g=res['geometry'][MAIN[o['reader']]]
        print(o['name'],g['questions'],'requests. Unclipped majority counts',g['first_slot_counts'])
        print('Replacement rates × 100',*(f"{k} {g['scores'][k]*100:.3f}" for k in ('D','F','E','R','equal')))
        print('Nested endpoints',g['exact_floor'],'of which local ranks still change',g['hidden_change'])
        print('Policy     First  Second     Gap    Mean   Minimum per request   Original')
        for v in o['columns']:
            print(f'{v:8}',*(f"{100*res['means'][k+'.'+v]:7.3f}" for k in ('first','second','gap','avg','both','original')))
        if a.inference:
            for k,z in res['inference']['scores'].items():
                endpoints=(f"{100*z['sim_lo']:7.3f} to {100*z['sim_hi']:7.3f}"
                           if 'sim_lo' in z else 'no variation')
                print(f"{k:18} {100*z['est']:7.3f}   {endpoints}")
    if a.json:
        print(json.dumps(results,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
