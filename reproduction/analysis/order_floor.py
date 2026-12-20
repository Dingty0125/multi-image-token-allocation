"""Worst second-answer performance on the two original short-document panels.

Recipients are always uniform. Suppliers are constrained differently for L, D and I.
Grade perturbations are a simultaneous lower-envelope question, separate from
sensitivity of any particular transcript. This analysis is exploratory.
"""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import numpy as np
from . import order_inputs as source, order_scores as metrics, order_effects as checks
from .panels import intervals

PANELS=('double','triple')
CELLS=source.menus.CELLS
TERMS=('T','J_L','J_D','D-Z','I-Z')
TAGS=('first','any_tie')
DRAWS=10000
SEEDS=(261350,261351)
CATEGORIES=('all','mixed','constant')
mean=metrics.mean


def capped(row):
    """Minimum expectation with probabilities bounded by 2/(n−1)."""
    ordered=sorted(row)
    k,r=divmod(len(ordered),2)
    return (2*sum(ordered[:k],F())+(ordered[k] if r else 0))/len(ordered)


def risk(record,tag):
    """One signed cost per arrow at a derangement, after merging every physical alias."""
    n=record.n
    a=[[F()]*n for _ in range(n)]
    b=[[F()]*n for _ in range(n)]
    credit=[]
    relaxed=[]
    discrepancy=[]
    flags=0
    for j,row in enumerate(record.uniform):
        m=len(row)
        assert m in (2,3) and len({c.key for c in row})==m
        route=[r[j].page for r in record.cross]
        assert [row[p] for p in route]==[r[j] for r in record.cross]
        active=[i for i in range(n) if i!=j]
        fixed=[t.grade for t in row]
        free=[getattr(t,tag) for t in row]
        flags+=sum(free)
        values=list(product(*[(F(0),F(1)) if f else (v,) for v,f in zip(fixed,free,strict=True)]))
        slot=route[j]
        credit.append(min(t[slot]-mean(t) for t in values))
        def margin(t):
            w=t[slot]+mean(t)
            return [2*t[k]-w for k in route]
        def gain(t):
            mid=mean(t)
            return [t[k]-mid for k in route]
        ref=margin(fixed)
        margins=list(map(margin,values))
        gains=list(map(gain,values))
        for i in active:
            a[i][j]=min(q[i] for q in margins)
            b[i][j]=min(q[i] for q in gains)
        relaxed.append(min(capped(q[i] for i in active) for q in margins))
        discrepancy.append(min(capped(q[i]-ref[i] for i in active) for q in margins))
    def minimum(matrix):
        t,d=checks.scale(matrix)
        return dict(scale=d,**checks.permute(t,d,-1))
    cert={'J_D':minimum(a),'D-Z':minimum(b)}
    summary={'T':mean(credit),'J_D':cert['J_D']['cross'],'D-Z':cert['D-Z']['cross'],
             'I-Z':mean(min(b[i][j] for i in range(n) if i!=j) for j in range(n))}
    assert max(discrepancy)<=0
    return summary,dict(cap=mean(relaxed),delta=mean(discrepancy),flags=flags),cert


def display(case):
    view,=case.displays
    n=case.n
    assert case.Z is not None
    raw=checks.analyze(case.table,[case.table[i][i] for i in range(n)],enumerate_local=False)
    c,z=case.C,case.Z
    other=raw['second']
    l,d=other['Low'],other['Min']
    i=mean(min(case.table[t][j] for t in range(n) if t!=j) for j in range(n))
    assert i<=d<=l<=other['Uniform']
    fixed=dict(T=c-z,J_L=2*l-c-z,J_D=2*d-c-z)
    fixed.update({'D-Z':d-z,'I-Z':i-z})
    assert tuple(fixed)==TERMS
    constant=len({view.cross[t][t].page for t in range(n)})==1
    if constant:assert c==i==d==l
    stats=dict(**fixed,C=c,Z=z,I=i,D=d,L=l,O=other['Uniform'])
    proof=dict(gallery=case.ids[0],group=case.group,mass=case.mass,constant=constant,
               n=n,nominal=fixed,risk={})
    earlier=fixed
    for tag in TAGS:
        robust,details,cert=risk(view,tag)
        options=(robust['J_D'],details['cap'],fixed['J_L']+details['delta'])
        robust['J_L']=max(options)
        assert all(robust[k]<=earlier[k] for k in TERMS)
        assert robust['I-Z']<=robust['D-Z'] and robust['J_D']<=robust['J_L']
        if not details['flags']:assert robust==fixed
        earlier=robust
        stats.update({tag+'.'+k:v for k,v in robust.items()})
        proof['risk'][tag]=dict(lower=robust,certificates=cert,**details)
    return stats,proof


def study(cases):
    rows={c:[display(e) for e in values] for c,values in cases.items()}
    base=[s for v,s in rows[CELLS[0]]]
    for j,t in enumerate(base):
        assert all(all(r[j][1][k]==t[k] for k in ('mass','constant','n','gallery','group')) for r in rows.values())
    groups={}
    for name in CATEGORIES:
        indices=[j for j,s in enumerate(base) if name=='all' or s['constant']==(name=='constant')]
        w=[base[j]['mass'] for j in indices]
        total=sum(w)
        assert total>0
        cells={}
        for c,r in rows.items():
            pt=metrics.combine([r[j][0] for j in indices],w)
            pt['share']={k:(pt[k]-pt['Z'])/pt['T'] if pt['T']>0 else None for k in ('L','D','I')}
            cells[c]=pt
        groups[name]=dict(mass=total,cases=len(w),inputs=sum(base[j]['n'] for j in indices),
                          groups=len({base[j]['group'] for j in indices}),cells=cells)
    for name,g in groups.items():
        g['weight']=g['mass']/groups['all']['mass']
    for c in CELLS:
        for k in TERMS:
            assert groups['all']['cells'][c][k]==sum(groups[s]['weight']*groups[s]['cells'][c][k]
                                                     for s in CATEGORIES[1:])
    return groups,{c:[t for _,t in r] for c,r in rows.items()}


def assemble(name,records,ids,count,subset):
    """One row per independent resampling unit. Preserve zero weights."""
    labels=[name+'.'+c+'.'+k for c in CELLS for k in TERMS]
    w=[F()]*count
    total=np.zeros((count,len(labels)))
    for e in records[CELLS[0]]:
        if subset=='mixed' and e['constant']:continue
        w[ids[e['group']]]+=e['mass']
    for i,c in enumerate(CELLS):
        for e in records[c]:
            if subset=='mixed' and e['constant']:continue
            group=ids[e['group']]
            total[group,len(TERMS)*i:len(TERMS)*(i+1)]+=[float(e['mass']*e['nominal'][k]) for k in TERMS]
    return labels,np.array(w,float),total


def resamples(n,rng):
    indexes=rng.integers(n,size=(DRAWS,n))
    return np.stack([np.bincount(r,minlength=n) for r in indexes])


def family(summary,ledger,units,subset,joined):
    seed=SEEDS[int(joined)]
    rng=np.random.default_rng(seed)
    merged=resamples(units['groups'],rng) if joined else None
    names=[]
    points=[]
    draws=[]
    law={}
    for panel in PANELS:
        native=len(units['links'][panel])
        ids=units['links'][panel] if joined else list(range(native))
        counts=merged if joined else resamples(native,rng)
        ks,w,y=assemble(panel,ledger[panel],ids,counts.shape[1],subset)
        den=counts@w
        if den.min()<=0:
            return dict(valid=False,reason='empty denominator',panel=panel,seed=seed)
        names+=ks
        pt=y.sum(axis=0)/w.sum()
        b=summary[panel][subset]
        exact=[b['cells'][c][k] for c in CELLS for k in TERMS]
        assert np.max(np.abs(pt-np.array(exact,float)))<1e-11 and abs(float(b['mass'])-w.sum())<1e-11
        points.extend(pt)
        draws.append((counts@y)/den[:,None])
        law[panel]=dict(groups=counts.shape[1],active=int(np.count_nonzero(w)),
                        min_mass=float(den.min()),max_mass=float(den.max()))
    assert len(names)==60
    result=intervals(np.array(points),np.concatenate(draws,axis=1),names)
    decisions={}
    for k in TERMS:
        items=[q for label,q in result['scores'].items() if label.endswith('.'+k)]
        assert len(items)==12
        decisions[k]=dict(positive=sum(v.get('sim_lo',0)>0 for v in items),
                          negative=sum(v.get('sim_hi',0)<0 for v in items))
    return dict(valid=True,seed=seed,resampling=law,decisions=decisions,**result)


def run(root=source.DATA):
    info=json.loads((root/'order-groups.json').read_bytes())
    assert set(info)=={'links','order','groups','distinct'}
    assert sorted(set(sum(info['links'].values(),[])))==list(range(info['groups']))
    summary={}
    proof={}
    for name in PANELS:
        assert info['order'][name]==source.source.known.pages.link.read(source.source.folder(
            root,source.source.ROUTES[name]))['order']
        assert len(info['links'][name])==source.source.EXPECTED[name][0]
        summary[name],proof[name]=study(source.blocks(name,root))
    result={k:{v:family(summary,proof,info,k,v=='linked') for v in ('original','linked')} for k in CATEGORIES[:2]}
    return metrics.floating(dict(panels=summary,tests=result,linked_groups=info['groups'])),proof


def main():
    if not __debug__:raise RuntimeError('keep checks enabled')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=source.DATA)
    p.add_argument('--out',type=Path)
    p.add_argument('--certificates',type=Path)
    args=p.parse_args()
    summary,proof=run(args.data)
    if args.certificates:
        with args.certificates.open('xb') as f:f.write(source.packed(proof))
    r=json.dumps(summary,allow_nan=False,indent=2)
    if args.out:
        with args.out.open('x') as f:f.write(r+'\n')
    else:print(r)


if __name__=='__main__':main()
