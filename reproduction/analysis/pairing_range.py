"""Attainable average grades under all fair two-request matchings of fixed inputs."""
from pathlib import Path
from math import fsum
from collections import Counter,defaultdict
import argparse,json
import numpy as np
from . import arrival_inputs as data, arrival_stats as stats, arrival_intervals as ci
from . import pairing_bounds as bounds, pairing_laws as laws
from .arrival_policy import CELLS,PAGES
from .orientation import near

SEEDS={'double':261282,'triple':261283,'window':261284}
NAMES=tuple(cell+'.'+k for cell in CELLS for k in laws.TERMS)


def draws(panel):
    n=ci.UNITS[panel]
    samples=np.random.default_rng(SEEDS[panel]).integers(n,size=(10000,n))
    return np.stack([np.bincount(row,minlength=n) for row in samples])


def cases(panel,galleries):
    order=sorted(galleries,key=lambda g:g['gallery'])
    d=2 if panel=='window' else 1
    assert len(order)%d==0
    results=[]
    for j in range(0,len(order),d):
        displays=order[j:j+d]
        g=displays[0]
        n=len(g['questions'])
        assert all(v['group']==g['group'] and v['display']==k and len(v['questions'])==n
                   for k,v in enumerate(displays))
        if d==2:
            assert n==4 and all(v['mass']==.5 for v in displays)
            for u,v in zip(*(t['questions'] for t in displays),strict=True):
                assert u['selector_text']==v['selector_text']
        meta=dict(group=g['group'],galleries=[v['gallery'] for v in displays],n=n,
                  mass=fsum(v['mass'] for v in displays))
        readings={c:laws.inputs(displays,*c.split('.'),PAGES[panel]) for c in CELLS}
        results.append((meta,readings))
    return results


def consequence(scores,cell):
    result={}
    for base in bounds.CONTROLS:
        lo,hi=[scores[cell+'.'+k+'-'+base] for k in bounds.ENDPOINTS]
        assert lo['est']<=hi['est']+1.e-12
        options=dict(robust_positive=lo.get('sim_lo',0)>0,
                     robust_negative=hi.get('sim_hi',0)<0,
                     spans=lo.get('sim_hi',0)<0 and hi.get('sim_lo',0)>0)
        assert sum(options.values())<=1
        result[base]=options
    return result


def summary(items):
    """A level, the same level on each size stratum, and local crossings."""
    assert items
    by_size=defaultdict(list)
    def average(rows):
        return stats.average([row['levels'] for row in rows],[row['mass'] for row in rows])
    for row in items:by_size[str(row['n'])].append(row)
    scores=average(items)
    split={n:dict(cases=len(t),mass=fsum(r['mass'] for r in t),levels=average(t))
           for n,t in by_size.items()}
    widths=[row['levels']['width'] for row in items]
    info=dict(cases=len(items),positive_width=sum(x>0 for x in widths),
              maximum_width=max(widths),strata=split,local_spans={})
    for c in bounds.CONTROLS:
        def local(r):
            return r['gaps']['lower-'+c]<0 and r['gaps']['upper-'+c]>0
        rows=[r for r in items if local(r)]
        info['local_spans'][c]=dict(count=len(rows),
                 share=fsum(r['mass'] for r in rows)/fsum(r['mass'] for r in items))
    near(scores['upper']-scores['lower'],scores['width'])
    if 'H' in scores:
        fixed=[scores[k] for k in bounds.FIXED]
        near(fsum(fixed)/3,scores['uniform'])
        assert max(fixed)<=scores['upper']+1.e-12 and min(fixed)>=scores['lower']-1.e-12
        info['tailoring']=dict(high=scores['upper']-max(fixed),low=min(fixed)-scores['lower'],
                               fixed_max=max(fixed),fixed_min=min(fixed))
    return scores,info


def aggregate(panel,inputs,weights,counts,metric):
    assert len(NAMES)==len(set(NAMES))==48
    matrix=np.zeros((len(weights),48,5))
    full={};eligible={};descriptive={};cost={};proof={}
    locations=np.zeros_like(weights)
    for m,_ in inputs:
        if m['n']>1:locations[m['group']]+=m['mass']
    near(weights,locations)
    for j,c in enumerate(CELLS):
        records=[]
        charged={k:Counter() for k in laws.CHARGED}
        actual={k:Counter() for k in laws.CHARGED}
        for meta,tables in inputs:
            levels,grid,witnesses,ledger=laws.compute(tables[c],metric)
            group,w,n=meta['group'],meta['mass'],meta['n']
            gaps={k:float(x) for k,x in zip(laws.TERMS,grid[:,0],strict=True)}
            records.append(dict(**meta,levels=levels,witnesses=witnesses,gaps=gaps))
            if n<2:continue
            matrix[group,8*j:8*j+8]+=w*grid
            for name,fees in ledger.items():
                actual[name].update({k:t*len(meta['galleries']) for k,t in fees.items()})
                charged[name].update({k:t*w/n for k,t in fees.items()})
        subset=[r for r in records if r['n']>=2]
        eligible[c],descriptive[c]=summary(subset)
        full[c]=stats.average([r['levels'] for r in records],[r['mass'] for r in records])
        proof[c]=records
        bill={name:{k:float(v/weights.sum()) for k,v in t.items()} for name,t in charged.items()}
        cost[c]=dict(raw={k:dict(t) for k,t in actual.items()},weighted=bill)
        for key in laws.CHARGED:
            near(bill[key]['visual'],576.)
            near(bill[key]['inputs'],1.)
            assert actual[key]['inputs']==data.EXPECTED[panel][5]
            assert actual[key]['visual']==576*actual[key]['inputs']
    result=ci.analyze(matrix,weights,counts,NAMES,SEEDS[panel])
    assert result['draws']==10000 and result['planned']==48
    result['decisions']={c:consequence(result['scores'],c) for c in CELLS}
    for c in CELLS:
        for label in laws.TERMS:
            k,b=label.split('-')
            near(result['scores'][c+'.'+label]['est'],eligible[c][k]-eligible[c][b])
    return dict(eligible=eligible,full=full,details=descriptive,charges=cost,schedules=proof,inference=result)


def report(panel,galleries):
    if not __debug__:raise RuntimeError('enable assertions')
    if panel not in SEEDS:raise ValueError('unknown cohort')
    weights,design=stats.cohort(panel,galleries)
    counts=draws(panel)
    inputs=cases(panel,galleries)
    tables={k:aggregate(panel,inputs,weights,counts,i) for i,k in enumerate(stats.METRICS)}
    return dict(panel=panel,primary=stats.METRICS[0],design=design,panels=tables)


def rebuild(panel,root=data.DATA):
    views,_=data.read(panel,root)
    return report(panel,views)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel',choices=SEEDS)
    parser.add_argument('--data',type=Path,default=data.DATA)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    out=json.dumps(rebuild(args.panel,args.data),allow_nan=False)
    if args.out:
        with args.out.open('x') as f:f.write(out+'\n')
    else:print(out)
