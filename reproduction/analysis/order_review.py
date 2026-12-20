"""Numerical checks on casewise envelopes and a fixed four-price impossibility bound."""
from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import numpy as np
from . import order_floor as floor,order_types as types

inputs=types.data
V=types.V
PRICES=(('3.one',1,16),('7.one',1,11),('7.ratio',-1,11),('s.ratio',-1,12))
SEED_PAIRS=tuple((261352+2*j,261353+2*j) for j in range(32))


def signed(a,b):
    """Worst a minus b over caps and first-step ties, cancelling a shared physical action."""
    if a.key==b.key:
        assert a==b
        return F()
    return (F() if a.first else a.grade)-(F(1) if b.first else b.grade)


def adverse(case,sign):
    # k is the supplier. j is the recipient. Compute the worst shared minus Short
    # or Short minus shared. The same grading of every call works for the entire margin.
    def term(view,k,j):
        short,=view.controls['Short'][j]
        assert short[0]==1
        a,b=view.cross[k][j],short[1]
        return signed(a,b) if sign==1 else signed(b,a)
    return [[types.mean(term(g,i,j) for g in case.displays) for j in V] for i in V]


def price_row(unit):
    first=F()
    g=[[F()]*4 for _ in V]
    assert sum(r[2] for r in PRICES)==50
    for c,sign,v in PRICES:
        weight=F(v,50)
        row=adverse(unit.cases[c],sign)
        first+=weight*types.mean(row[j][j] for j in V)
        # The negative-side margin is already Short minus Shared. Apply the reverse law.
        for i,j in types.permutations(V,2):
            g[i][j]+=weight*(row[i][j] if sign==1 else row[j][i])
    d=[g[i][j]-g[j][i] for i,j in types.EDGES]
    if unit.code==2:
        assert g[0][2]-g[0][3]-g[1][2]+g[1][3]==0
        assert g[2][0]-g[2][1]-g[3][0]+g[3][1]==0
    return first,g,types.dot(unit.a,d)/4,types.dot(unit.b,d)/4


def weighted(book):
    maxima=[]
    points=[]
    for unit in book:
        c,g,a,b=price_row(unit)
        values=[]
        for p in types.KNOTS:
            m=sum(types.q(p,i,j)*(g[i][j]+g[j][i]) for i,j in types.EDGES)/4+c/2
            gain,x,y=types.argmax(unit.code,p,a,b)
            direct=types.couple(unit,p,x,y)['X']
            assert m+gain==(c+sum(g[i][j]*direct[i][j] for i,j in types.permutations(V,2)))/2
            values.append(m+gain)
        maxima.append(max(values))
        points.append(values)
    mixed=types.mean(maxima)
    common=max(types.mean(z) for z in zip(*points))
    assert common<=mixed
    return dict(prices=PRICES,common=common,case=mixed),points


def corners(case,tag):
    """Exhaustive on this corpus only. h free actions require 2**h circulations."""
    view,=case.displays
    n=case.n
    rows=view.uniform
    picks=[row[0].page for row in view.cross]
    nominal=[[c.grade for c in row] for row in rows]
    keys=[(j,u) for j,row in enumerate(rows) for u,c in enumerate(row) if getattr(c,tag)]
    assert len(keys)<=7
    best=None
    for vector in product((F(),F(1)),repeat=len(keys)):
        for (i,j),v in zip(keys,vector,strict=True):nominal[i][j]=v
        matrix=[[row[k] for row in nominal] for k in picks]
        assert all(view.cross[i][j].page==picks[i] for i in range(n) for j in range(n))
        a,den=types.check.scale(matrix)
        cert=types.check.circulation(a,den)
        o=F(sum(map(sum,a)),den*n*(n-1))
        c=types.mean(matrix[j][j] for j in range(n))
        z=types.mean(types.mean(row) for row in nominal)
        # The certified Y width equals the distance from uniform to Low for the second grade.
        margin=2*(o-cert['difference'])-c-z
        if best is None or margin<best['value']:
            best=dict(value=margin,corner=list(map(int,vector)),den=den,flow=cert)
    assert best is not None
    return best,2**len(keys)


def compare(cases,ledger):
    lower={}
    groups={}
    for c,values in cases.items():
        lower[c]=[]
        seen=[]
        w=[]
        for item,rec in zip(values,ledger[c],strict=True):
            record={}
            agg={}
            for tag in floor.TAGS:
                best,count=corners(item,tag)
                base=rec['risk'][tag]
                assert count==2**base['flags']
                bound=base['lower']['J_L']
                assert bound<=best['value']<=rec['nominal']['J_L']
                record[tag]=best
                agg[tag+'.exact']=best['value']
                agg[tag+'.guarantee']=bound
                agg[tag+'.change']=best['value']-bound
            assert record['any_tie']['value']<=record['first']['value']
            lower[c].append(record)
            seen.append(agg)
            w.append(item.mass)
        groups[c]=types.score.combine(seen,w)
    totals={}
    for tag in floor.TAGS:
        totals[tag]=dict(strict=sum(v[tag]['value']>row['risk'][tag]['lower']['J_L']
            for c in cases for v,row in zip(lower[c],ledger[c],strict=True)),
            corners=sum(2**row['risk'][tag]['flags'] for items in ledger.values() for row in items))
    return dict(cells=groups,counts=totals),lower


def repetitions(ledger,units,linked):
    blocks=[]
    point=[]
    labels=[]
    included=[]
    for panel in floor.PANELS:
        n=len(units['links'][panel])
        ids=units['links'][panel] if linked else list(range(n))
        size=units['groups'] if linked else n
        names,w,total=floor.assemble(panel,ledger[panel],ids,size,'all')
        blocks.append((w,total))
        point.extend(total.sum(axis=0)/w.sum())
        labels.extend(names)
        included.append(set(ids))
    point=np.array(point)
    trials=[]
    draws=[]
    for pair in SEED_PAIRS:
        seed=pair[int(linked)]
        rng=np.random.default_rng(seed)
        same=floor.resamples(units['groups'],rng) if linked else None
        trial=[]
        for w,total in blocks:
            counts=same if linked else floor.resamples(len(w),rng)
            den=counts@w
            assert den.min()>0
            trial.append((counts@total)/den[:,None])
        x=np.column_stack(trial)
        draws.append(x)
        trials.append(dict(seed=seed,**floor.intervals(point,x,labels)))
    full=floor.intervals(point,np.vstack(draws),labels)
    summary={}
    for label in labels:
        data=[q['scores'][label] for q in trials]
        assert all('sim_lo' in x for x in data)
        z=np.array([x['sim_lo'] for x in data])
        h=np.array([x['sim_hi'] for x in data])
        summary[label]=dict(above=int((z>0).sum()),below=int((h<0).sum()),
                            lower=[float(z.min()),float(np.median(z)),float(z.max())],
                            upper=[float(h.min()),float(np.median(h)),float(h.max())])
    return dict(runs=len(draws),pooled=full,summary=summary,
                shared_groups=len(included[0]&included[1]) if linked else 0),trials


def run(root=inputs.DATA):
    units=json.loads((root/'order-groups.json').read_bytes())
    p,book=weighted(types.read(root))
    logs={}
    stats={}
    precise={}
    for name in floor.PANELS:
        cases=inputs.blocks(name,root)
        _,logs[name]=floor.study(cases)
        stats[name],precise[name]=compare(cases,logs[name])
    calibration={}
    paths={}
    for k in ('original','linked'):
        calibration[k],paths[k]=repetitions(logs,units,k=='linked')
    report=dict(adverse=p,sharp=stats,stability=calibration)
    return types.score.floating(report),dict(summary=report,repetitions=paths,corners=precise,knots=book)


def main():
    if not __debug__:raise RuntimeError('keep checks enabled')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=inputs.DATA)
    p.add_argument('--out',type=Path)
    p.add_argument('--certificates',type=Path)
    args=p.parse_args()
    a,b=run(args.data)
    if args.certificates:
        with args.certificates.open('xb') as f:f.write(inputs.packed(b))
    text=json.dumps(a,allow_nan=False,indent=2)
    if args.out:
        with args.out.open('x') as f:f.write(text+'\n')
    else:print(text)


if __name__=='__main__':main()
