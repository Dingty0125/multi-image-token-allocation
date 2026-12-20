"""Joint transfer certificates. One action per ordered input for all reader and budget cells."""
import argparse
from fractions import Fraction as F
import json
from . import transfer_lp as lp
from . import transfer_data as d

NAMES=tuple('.'.join(pair) for pair in d.CELLS)
LABEL='Page'
FIELDS=(*NAMES,LABEL)
SCHEMES=('Individual+Page','Answers','Answers+Page')


def inputs(panel,root=d.arrivals.DATA):
    paired=panel=='window'
    views=d.loaded(panel,root)
    rows,chosen,p=d.table(views,paired=paired)
    if paired:
        for row in rows:
            assert len(row)==2
            for r in row:
                c,o,z,h=r
                assert z>0 and c in (0,2*z)
                assert h==c-z and d.transform(r,'J')==-F(5,3)*h
    cols={}
    for cell,name in zip(d.CELLS,NAMES,strict=True):
        pay,t,q=d.table(views,cell=cell,metric='default.score',paired=paired)
        assert chosen==t and q==p
        cols[name]=pay
    cols[LABEL]=rows
    assert all(len(x)==len(chosen) for x in cols.values())
    assert all(len(x[i])==len(r) for x in cols.values() for i,r in enumerate(rows))
    assert len(chosen)==d.arrivals.EXPECTED[panel][5]
    return cols,chosen


def vector(cols,anchor,extras=()):
    values={}
    for name,rows in cols.items():
        v=list(d.evaluate(rows,anchor))
        for i,t,w in extras:
            for j,delta in enumerate(lp.minus(rows[i][t],rows[i][anchor[i]])):
                v[j]+=w*delta
        values[name]=tuple(v)
    return values


def diagnostics(v,actual,name,objective):
    if objective=='Jfix':return 2*v[1]-actual[name][0]-v[2]
    assert objective in ('J','H-M')
    return d.transform(v,objective)


def recipe(panel):
    for key in (('J','H-M') if panel=='window' else ('J',)):
        for scheme in SCHEMES:
            for name in NAMES:
                yield key,scheme,name
            if scheme!='Individual+Page':yield key,scheme,'Max'
    for scheme in SCHEMES[1:]:yield 'Jfix',scheme,'Max'


def problem(spec,cols,chosen):
    key,scheme,target=spec
    assert scheme in SCHEMES
    assert target in NAMES or (target=='Max' and scheme!='Individual+Page')
    floors=(target,LABEL) if scheme=='Individual+Page' else NAMES if scheme=='Answers' else FIELDS
    goals=NAMES if target=='Max' else (target,)
    terms=[]
    for i,own in enumerate(chosen):
        row=[]
        for t in range(len(cols[LABEL][i])):
            b=tuple(cols[name][i][t][0]-cols[name][i][own][0] for name in floors)
            if key=='Jfix':
                diag=tuple(2*cols[name][i][t][1]-cols[name][i][own][0]-cols[name][i][t][2]
                           for name in goals)
            else:diag=tuple(d.transform(cols[name][i][t],key) for name in goals)
            row.append((b,diag))
        terms.append(row)
    return terms,floors,goals


def readable(point,actual):
    def label(v):return dict(value=float(v),exact=str(v))
    return {k:dict(C=label(v[0]),O=label(v[1]),Z=label(v[2]),HminusM=label(v[3]),
                   J=label(d.transform(v,'J')),Jfix=label(diagnostics(v,actual,k,'Jfix')))
            for k,v in point.items()}


def decision(lo,hi):
    assert lo<=hi
    if lo>0:return 'positive'
    if hi<0:return 'negative witness'
    if hi==lo:return 'zero'
    if hi==0:return 'nonpositive witness'
    return 'unresolved'


def case(spec,cols,chosen,actual,provided=None):
    terms,floors,goals=problem(spec,cols,chosen)
    witness=lp.solve(terms,chosen) if provided is None else provided
    anchor,extras,y,a=lp.verify(terms,witness)
    key,scheme,target=spec
    replay=witness['audit']
    point=vector(cols,anchor,extras)
    b=[point[name][0]-actual[name][0] for name in floors]
    v=[diagnostics(point[name],actual,name,key) for name in goals]
    assert min(b)>=0 and list(map(str,b))==replay['surplus']
    lo=F(replay['lower']);hi=F(replay['upper'])
    assert max(v)==hi and list(map(str,v))==replay['values']
    assert hi<=max(diagnostics(actual[name],actual,name,key) for name in goals)
    fixed=None
    rounded=replay['roundings']
    if rounded['best'] is not None:
        actions=list(anchor)
        for i,t in rounded['replacements']:actions[i]=t
        values=vector(cols,actions)
        assert min(values[name][0]-actual[name][0] for name in floors)>=0
        assert max(diagnostics(values[name],actual,name,key) for name in goals)==F(rounded['best'])
        fixed=readable(values,actual)
    info=dict(objective=key,scheme=scheme,target=target,floors=list(floors),goals=list(goals),
              positive_gain=all(actual[j][0]>actual[j][2] for j in goals),
              extra=len(extras),mixed=len(set(i for i,t,f in extras)),exact=lo==hi,
              gap=float(hi-lo),small=hi-lo<F(1,10**7),lower=float(lo),upper=float(hi),
              lower_exact=str(lo),upper_exact=str(hi),decision=decision(lo,hi),
              achieved=readable(point,actual),roundings=rounded,best_pure=fixed)
    return info,witness


def nested(panel,out):
    # For rigorous (possibly open) intervals, compare the lower bound of the
    # less constrained problem to the feasible upper bound of the tighter one.
    checked=0
    def compare(one,two):
        a=out['/'.join(one)]
        b=out['/'.join(two)]
        assert F(a['lower_exact'])<=F(b['upper_exact'])
        return 1
    for key,scheme,target in recipe(panel):
        left=key,scheme,target
        if scheme!='Answers+Page':
            checked+=compare(left,(key,'Answers+Page',target))
        if target!='Max' and scheme!='Individual+Page':
            checked+=compare(left,(key,scheme,'Max'))
        if key=='Jfix':
            checked+=compare(('J',scheme,'Max'),left)
    return checked


def file(panel,root=d.arrivals.DATA):
    assert panel in d.INPUTS
    return root/'transfer'/('joint-'+panel+'.json.gz')


def run(panel,root=d.arrivals.DATA,*,search=False):
    cols,chosen=inputs(panel,root)
    actual=vector(cols,chosen)
    loaded=None if search else d.arrivals.known.pages.link.read(file(panel,root))
    results={};book={}
    for spec in recipe(panel):
        code='/'.join(spec)
        z,w=case(spec,cols,chosen,actual,None if search else loaded[code])
        results[code]=z
        book[code]=w
    assert len(results)==(42 if panel=='window' else 22)
    if not search:assert book==loaded
    info=dict(panel=panel,requests=len(chosen),actual=readable(actual,actual),results=results,
              checked=nested(panel,results),exact=sum(v['exact'] for v in results.values()),
              max_gap=max(v['gap'] for v in results.values()))
    return info,book


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=d.INPUTS)
    p.add_argument('--search',action='store_true',help='find fresh certificates using SciPy')
    p.add_argument('--record',help='print witness for e.g. J/Answers+Page/Max')
    flags=p.parse_args()
    result,records=run(flags.panel,search=flags.search)
    answer=records[flags.record] if flags.record else result
    print(json.dumps(answer,indent=2,allow_nan=False))
