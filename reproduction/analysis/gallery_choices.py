"""Replay within-gallery assignment while keeping the received question and page pair fixed."""
import argparse
import json
from collections import defaultdict
from itertools import combinations
from math import comb, fsum, isclose
from statistics import fmean
import numpy as np
from . import document_mix as dm

SEED=261273
GRADES=('score','exact')
ENDPOINTS=['page']+[f'{k}.{g}' for g in GRADES for k in dm.WIDTHS]
TERMS=('coin','across','within','other')
KEYS=[f'{u}.{t}' for u in ENDPOINTS for t in TERMS]


def check(a,b):
    if not isclose(float(a),float(b),abs_tol=1.e-12,rel_tol=1.e-12):
        raise ValueError((a,b))


def collapse(rows,duplicates):
    """Keep all raw grades. Group identical requested inputs for a second calculation."""
    leader=list(range(len(rows)))
    repeated=set()
    for d in duplicates:
        a=d['rows']
        assert len(a)>1
        for t in a:
            assert t not in repeated and 0<=t<len(rows)
            repeated.add(t)
            leader[t]=a[0]
    members=defaultdict(list)
    for j,k in enumerate(leader):members[k].append(rows[j])
    for z in members.values():
        for field in ('gallery','group','slot'):
            assert len({x[field] for x in z})==1
    return list(members.values())


def groupby(inputs,field):
    out=defaultdict(list)
    for batch in inputs:out[batch[0][field]].append(batch)
    return dict(out)


def grade(r,endpoint):
    """Physical orientations are independent of h, including when that choice is wrong."""
    if endpoint=='page':
        return (float(r['target']==0),float(r['target']==1),False,False)
    k,g=endpoint.split('.')
    i,j=[dm.NAMES.index(k+'.'+p) for p in ('SG','GS')]
    assert r['same_input'][i]!=r['same_input'][j]
    return r[g][i],r[g][j],bool(r['tie'][i] or r['cap'][i]),bool(r['tie'][j] or r['cap'][j])


def observations(data,endpoint):
    """Input-specific grade differences and intervals under the original flags."""
    x=[];y=[];low=[];high=[]
    for rows in data:
        items=[grade(r,endpoint) for r in rows]
        x.append(fmean(z[0] for z in items))
        y.append(fmean(z[1] for z in items))
        low.append(fmean((0 if f else u)-(1 if t else v) for u,v,f,t in items))
        high.append(fmean((1 if f else u)-(0 if t else v) for u,v,f,t in items))
    h=[1-z[0]['slot'] for z in data]
    return np.array([h,x,y,low,high],dtype=float)


def extents(ds,c):
    """Enumerate every distinct assignment with c first-page choices."""
    n=len(ds)
    assert n and 0<=c<=n
    vals=[fsum(t) for t in combinations(ds,c)]
    assert len(vals)==comb(n,c)
    a=sorted(ds)
    check(min(vals),fsum(a[:c]))
    check(max(vals),fsum(a[n-c:]))
    check(fmean(vals),fsum(a)*c/n)
    return min(vals)/n,max(vals)/n


def term(coeff,d,lo,hi):
    v=coeff*d
    a=np.where(coeff>0,coeff*lo,coeff*hi)
    b=np.where(coeff>0,coeff*hi,coeff*lo)
    assert np.all((a<=v+1.e-14)&(v<=b+1.e-14))
    return np.array([v.mean(),a.mean(),b.mean()])


def one(data,endpoint):
    h,x,y,lo,hi=observations(data,endpoint)
    n=len(h)
    c=int(h.sum())
    d=x-y
    if n>1:
        other=(c-h)/(n-1)
        for j,t in enumerate(other):check(t,fmean(v for i,v in enumerate(h) if i!=j))
        assert np.allclose(h-other,(h-c/n)*n/(n-1),rtol=0,atol=1.e-14)
    else:other=np.array([.5])
    terms={k:term(v,d,lo,hi) for k,v in dict(coin=h-.5,across=np.full(n,c/n-.5),
                   within=h-c/n,other=h-other).items()}
    totals={k:float((y+v*d).mean()) for k,v in dict(predicted=h,opposite=1-h,coin=.5,
                                                        shuffled=c/n,other=other).items()}
    for t,s in (('coin','coin'),('within','shuffled'),('other','other')):
        check(totals['predicted']-totals[s],terms[t][0])
    check(totals['shuffled']-totals['coin'],terms['across'][0])
    check(totals['predicted']-totals['opposite'],2*terms['coin'][0])
    lower,upper=extents(d,c)
    totals.update(minimum=float(y.mean()+lower),maximum=float(y.mean()+upper))
    assert totals['minimum']-1.e-12<=totals['predicted']<=totals['maximum']+1.e-12
    if c in (0,n):
        check(terms['within'][0],0.)
        check(totals['minimum'],totals['maximum'])
    return totals,terms

def design(inputs):
    grouped=groupby(inputs,'group')
    assert set(grouped)==set(range(173))
    records=[]
    used=set()
    for j in range(173):
        tabs=groupby(grouped[j],'gallery')
        assert not set(tabs)&used
        used.update(tabs)
        for k,items in tabs.items():
            n=len(items)
            records.append((j,k,n/len(grouped[j]),items))
    assert used==set(range(184))
    return records


def overview(plan):
    def vary(v):return len(set(v))>1
    result=dict(groups=len(set(q[0] for q in plan)),galleries=len(plan),
                units=sum(len(data) for _,_,_,data in plan),eligible=0,singletons=0,
                eligible_mass=0.,vary_choice=0,vary_annotation=0,both_pure_labels=0,ambiguous_inputs=0)
    for _,_,w,data in plan:
        if len(data)>1:
            result['eligible']+=len(data)
            result['eligible_mass']+=w/result['groups']
        else:result['singletons']+=1
        result['vary_choice']+=int(vary(t[0]['slot'] for t in data))
        labels=[set(r['target'] for r in t) for t in data]
        result['ambiguous_inputs']+=sum(len(t)>1 for t in labels)
        result['vary_annotation']+=int(len(set.union(*labels))>1)
        result['both_pure_labels']+=int({0} in labels and {1} in labels)
    assert result['units']==result['eligible']+result['singletons']
    return result


def calculate(plan,endpoint):
    n=173
    stats=defaultdict(float)
    parts=defaultdict(lambda:np.zeros((n,3)))
    eligible=defaultdict(float)
    size=0.
    fallback=0.
    for j,k,weight,data in plan:
        scores,t=one(data,endpoint)
        for key,v in scores.items():stats[key]+=v*weight/n
        for key,v in t.items():parts[key][j]+=v*weight
        if len(data)>1:
            size+=weight/n
            for key in ('predicted','other','coin','shuffled'):eligible[key]+=scores[key]*weight/n
        else:fallback+=t['other'][0]*weight/n
    check((parts['across'][:,0]+parts['within'][:,0]).mean(),parts['coin'][:,0].mean())
    gap=eligible['predicted']-eligible['other']
    check(gap+fallback,parts['other'][:,0].mean())
    assert 0.<size<=1.+1.e-12
    per=dict(weight=size,contribution=gap,singleton_contribution=float(fallback),
             eligible_gap=gap/size,levels={k:v/size for k,v in eligible.items()})
    return dict(levels=dict(stats),eligible=per),parts


def evaluate(root=dm.DATA.parent):
    if not __debug__:raise RuntimeError('assertions required')
    z=dm.read(root/dm.DATA.name/(dm.KEY+'.json.gz'))
    parent=dm.summary(z,root)
    meta=dm.links.read(root/'execution/repeats.json.gz')
    return calculate_from(z,meta,parent)


def calculate_from(z,meta,parent):
    """Reconcile the physical readings with a given same-grade parent summary."""
    if not __debug__:raise RuntimeError('assertions required')
    dm.validate(z)
    assert [t['rows'] for t in meta['duplicates']]==[t['rows'] for t in z['duplicates']]
    raw=design([[r] for r in z['rows']])
    distinct=design(collapse(z['rows'],meta['duplicates']))
    counts=dict(original=overview(raw),distinct=overview(distinct))
    assert counts['original']['units']==834 and counts['distinct']['units']==831
    panels={}
    fields={}
    for e in ENDPOINTS:
        a,b=calculate(raw,e)
        c,d=calculate(distinct,e)
        panels[e]=dict(original=a,distinct=c)
        for name in TERMS:fields[e+'.'+name]=(d if name=='other' else b)[name]
        for h in (a,c):check(h['eligible']['weight'],counts['original' if h is a else 'distinct']['eligible_mass'])
        if e=='page':continue
        k,g=e.split('.')
        p=parent[g]
        x=p['gallery'][k]
        check(x['actual'],a['levels']['predicted'])
        check(x['expected'],a['levels']['shuffled'])
        check(x['change'],b['within'][:,0].mean())
        check(x['active'],counts['original']['vary_choice'])
        name=k+'.SG-GS'
        check(p['scores'][name]['est'],2*b['coin'][:,0].mean())
        for term,idx in [('adverse',1),('favorable',2)]:
            check(p['scores'][name][term],2*b['coin'][:,idx].mean())
        check(p['duplicate_checks']['distinct']['scores'][name],2*d['coin'][:,0].mean())
    assert list(fields)==KEYS and len(fields)==20
    matrix=np.stack(list(fields.values()),axis=1)
    assert matrix.shape==(173,20,3)
    assert np.allclose(matrix[:,1::4,0]+matrix[:,2::4,0],matrix[:,0::4,0])
    report=dm.execution.comparison(matrix[:,:,0],KEYS,SEED)
    report.update(seed=SEED,groups=173,descriptive=[])
    for j,key in enumerate(KEYS):
        r=report['scores'][key]
        x,lo,hi=map(float,matrix[:,j,:].mean(axis=0))
        check(x,r['est'])
        assert lo<=x+1.e-12 and x<=hi+1.e-12
        r.update(adverse=lo,favorable=hi)
        if 'sim_lo' not in r:report['descriptive'].append(key)
    return dict(counts=counts,panels=panels,analysis=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=dm.Path,default=dm.DATA.parent)
    print(json.dumps(evaluate(p.parse_args().data),allow_nan=False,indent=2))
