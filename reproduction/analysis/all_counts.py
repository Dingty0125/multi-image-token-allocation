"""Answer-level identifiability from all nonempty ordinary prefix allocations."""
from itertools import combinations
from pathlib import Path
import argparse
import json
import gzip
from .neighbor import POLS,geometry,validate,examine,load,DATA

WIDTHS=(96,192,287,288,289,384)
TOTAL=385**2-1
FULL=DATA.parent/'all_counts.json.gz'


def affected(sides):
    # Map the first and second exchanges onto the original left and right lists.
    assert len(sides)==2 and set(sides)<={0,1}
    pairs={}
    for j,(s,t) in enumerate(zip(sides,(144,252),strict=True)):
        x=t if s==1 else 288-t
        for other in range(385):
            counts=(other,x) if s else (x,other)
            pairs.setdefault(counts,[]).append(j)
    assert len(pairs)==770-(sides[0]!=sides[1])
    return pairs


def missing(row,labels):
    """Return the contrasts that are still observationally indistinguishable."""
    return {(i,j) for i,j in combinations(range(4),2) if labels[i]!=labels[j] and row[i]==row[j]}


def queries(readings,labels):
    need=missing([0]*4,labels)
    if not need:
        return dict(minimum=0,example=[],ambiguous=[])
    catalog={}
    for counts,row in sorted(readings.items()):
        key=tuple(sorted(missing(row,labels)))
        catalog.setdefault(key,counts)
    unresolved=need.copy()
    for cls in catalog:
        unresolved.intersection_update(cls)
    if unresolved:
        stuck=[[POLS[i],POLS[j]] for i,j in sorted(unresolved)]
        return dict(minimum=None,example=[],ambiguous=stuck)
    for size in range(1,4):
        for groups in combinations(catalog,size):
            if not set.intersection(need,*map(set,groups)):
                return dict(minimum=size,example=[list(catalog[g]) for g in groups],ambiguous=[])
    raise AssertionError('four alternatives can always be separated with at most three informative answers')


def probe(raw,sides,labels):
    obs=affected(sides)
    assert len(raw)==len(obs) and [tuple(x['counts']) for x in raw]==sorted(obs)
    main={}
    extra={}
    drift={}
    tie_count=cap_count=0
    positive={}
    gaps=[]
    for z in raw:
        pair=tuple(z['counts'])
        bits=obs[pair]
        def unpack(xs):
            must={}
            for name in POLS:
                v=tuple(name[k] for k in bits)
                must.setdefault(v,len(must))
            assert len(xs)==len(must)==2**len(bits)
            for x in xs:
                validate(x)
            return [xs[must[tuple(n[k] for k in bits)]][0] for n in POLS]
        main[pair]=unpack(z['paired'])
        if all(x[5]>0 and x[3]==0 for x in z['paired']):positive[pair]=main[pair]
        for x in z['paired']:
            tie_count+=int(x[5]==0)
            cap_count+=x[3]
            gaps.append(x[5])
        assert ('extra' in z)==(sum(pair) in WIDTHS or len(bits)==2)
        if 'extra' in z:
            assert set(z['extra'])=={'plain','single','native'}
            for s,y in z['extra'].items():
                r=unpack(y)
                extra.setdefault(s,{})[pair]=r
                if r!=main[pair]:
                    drift.setdefault(s,[]).append(list(pair))
    differences=[list(p) for p,z in main.items() if len(set(z))>1]
    other={s:[list(p) for p,z in readings.items() if len(set(z))>1] for s,readings in extra.items()}
    analysis={}
    for name,options in [('fixed',(288,)),('rates',(96,192,288,384)),('near',(287,288,289)),
                          ('both',WIDTHS),('all',None)]:
        d={p:y for p,y in main.items() if options is None or sum(p) in options}
        analysis[name]=dict(total=TOTAL if options is None else sum(k+1 for k in options),
                            affected=len(d),unequal=sum(len(set(z))>1 for z in d.values()),
                            answer=queries(d,labels),policy=queries(d,list(POLS)),
                            positive_unequal=sum(len(set(v))>1 for p,v in d.items() if p in positive),
                            positive_answer=queries({p:v for p,v in d.items() if p in positive},labels))
    return dict(sides=sides,labels=labels,main_generations=len(gaps),ties=tie_count,
                caps=cap_count,distinguishing=differences,extra=other,drift=drift,analysis=analysis)


def report(evidence,witnesses):
    assert len(evidence)==len(witnesses)
    records=[]
    for k,d in zip(evidence,witnesses,strict=True):
        sides=[d['side']]*2 if type(d['side'])==int else d['side']
        assert k['sides']==sides and k['ranks']==d['ranks']
        geometry(k['ranks'],sides)
        assert len(k['orders'])==2
        for i,(original,z) in enumerate(zip(d['orders'],k['orders'],strict=True)):
            obs=examine(original['replay'])
            values=[obs['policies'][n]['crossed'] for n in POLS]
            results=probe(z,sides,[m-c for m,c in values])
            records.append(dict(display=i,source=k['source'],**results))
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=DATA.parent)
    folder=p.parse_args().folder
    histories=[load(folder/(key+'.json.gz')) for key in ('neighbor','joint')]
    print(json.dumps(report(load(folder/FULL.name),histories),indent=2))
