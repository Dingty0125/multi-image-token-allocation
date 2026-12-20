"""What can be learned from the entire empirical law of the two preview scores?

An after-the-fact counterexample. It moves score pairs between questions and
uses the observed grades. It does not describe a runnable retrieval system.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
import argparse
import gzip
import json

from .retrieval import (KEYS,DATA,certify,dataset,evaluate,number,pairs,real_slots,
                        weight_map)
from .preview import choose,FILE

SCENARIO=DATA.parent/'permutation.json'
ACTIONS=(3,4,5,11,12)
FIELDS=('score','strict')

def source():
    rows=dataset()[KEYS[0]]
    ids=[r['input_group'] for r in rows]
    groups=[r['group'] for r in rows]
    sizes=Counter(groups)
    strata=[(sizes[r['group']],r['annotated']) for r in rows]
    return rows,ids,groups,strata

def move_scores(slots):
    """Use a disjoint transposition for each opposite pair of changed decisions."""
    rows,ids,groups,strata=source()
    old=real_slots()
    if len(slots)!=len(old):
        raise ValueError('different input count')
    repeated=Counter(ids)
    swap=list(range(len(rows)))
    waiting=defaultdict(lambda:([],[]))
    for i,(a,b) in enumerate(zip(old,slots)):
        if type(b) is not int or b not in (0,1):
            raise ValueError('invalid page choice')
        if a!=b:
            if repeated[ids[i]]>1:
                raise ValueError('changed a duplicate choice')
            waiting[strata[i]][a].append(i)
    for n0,n1 in waiting.values():
        for i,j in zip(n0,n1,strict=True):
            swap[i]=j
            swap[j]=i
    return swap

def checked_swap(swap,path=FILE):
    rows,ids,groups,strata=source()
    records=[tuple(v) for v in json.loads(gzip.decompress(path.read_bytes()))]
    n=len(rows)
    if len(records)!=n or sorted(swap)!=list(range(n)) or any(type(j) is not int for j in swap):
        raise ValueError('expected a permutation')
    counts=Counter(ids)
    if any(swap[j]!=i or (counts[ids[i]]>1 and i!=j) for i,j in enumerate(swap)):
        raise ValueError('invalid shared-input permutation')
    alternative=[records[i] for i in swap]
    if Counter(zip(strata,records))!=Counter(zip(strata,alternative)):
        raise ValueError('different empirical distribution of size, true slot and score pair')
    unique={}
    for k,p,q in zip(ids,records,alternative,strict=True):
        if unique.setdefault(k,(p,q))!=(p,q):
            raise ValueError('inconsistent assignment for duplicate question')
    if [choose(p) for p in records]!=real_slots():
        raise ValueError('incorrect baseline score file')
    return [choose(q) for q in alternative]

def menu_value(key,field,weight,cap='observed',policy=None):
    """One action per distinct input. Extremes refer to the menu grade."""
    credits=defaultdict(lambda:[F(0)]*len(ACTIONS))
    for r,w in zip(dataset()[key],weight_map()[weight],strict=True):
        for i,j in enumerate(ACTIONS):
            grade=number(r[field][j])
            if cap!='observed' and r['cap'][j]:
                grade=F(int(cap=='high'))
            credits[r['input_group']][i]+=w*grade
    if policy is None:
        return sum(max(row) for row in credits.values())
    if (set(range(len(policy)))!=set(credits)
            or not all(type(i) is int and i in range(len(ACTIONS)) for i in policy)):
        raise ValueError('invalid alternative on balanced support')
    return sum(row[policy[u]] for u,row in credits.items())

def upper(key,slots,field,weight,policy=None,adverse=True):
    # Compute both terms directly for adversarial cap scoring.
    t=sum(w*(F(1) if adverse and r['cap'][0 if d else 8] else number(r[field][0 if d else 8]))
          for w,r,d in zip(weight_map()[weight],dataset()[key],slots,strict=True))
    return t-menu_value(key,field,weight,'low' if adverse else 'observed',policy)

def partition_minimum(values,weights,errors,strata):
    """Fix the exact number of errors per stratum. Relax ties between duplicates."""
    budget=Counter()
    changes=defaultdict(list)
    total=F(0)
    for (t,f),w,e,s in zip(values,weights,errors,strata,strict=True):
        if e not in (0,1) or w<=0:
            raise ValueError('invalid error mask or weight')
        total+=w*t
        budget[s]+=e
        changes[s].append(w*(f-t))
    return total+sum(sum(sorted(items)[:budget[s]]) for s,items in changes.items())

def by_stratum(coefficients,effect,field='score',cap='observed',weight='component',unit='group'):
    rows,ids,groups,size_label=source()
    if len(coefficients)!=len(KEYS) or min(coefficients)<0 or sum(coefficients)<=0:
        raise ValueError('invalid mixture of readers')
    coeff=[F(v,sum(coefficients)) for v in coefficients]
    codes={'group':groups,'size':[s for s,y in size_label],
           'gallery':[r['display'] for r in rows]}[unit]
    strata=[(u,r['annotated']) for u,r in zip(codes,rows)]
    errors=[int(r['annotated']!=r['slot']) for r in rows]
    values=[]
    for outcomes in zip(*(pairs(k,effect,field,cap) for k in KEYS),strict=True):
        values.append(tuple(sum(c*y[j] for c,y in zip(coeff,outcomes)) for j in (0,1)))
    return partition_minimum(values,weight_map()[weight],errors,strata)

def check(obj):
    if set(obj)!={'swap','menu'}:
        raise ValueError('unexpected witness columns')
    slots=checked_swap(obj['swap'])
    policy=obj['menu']
    check0=certify('menu',slots)
    if move_scores(slots)!=obj['swap']:
        raise ValueError('noncanonical swaps')
    report=[]
    for i,key in enumerate(KEYS):
        coeff=[int(i==j) for j in range(len(KEYS))]
        for field in FIELDS:
            for weight in ('component','row'):
                original=evaluate(key,real_slots(),'O-Wmax',field,weight)
                lower=evaluate(key,real_slots(),'O-Wmax',field,weight,'low')
                changed=evaluate(key,slots,'O-Wmax',field,weight)
                highest=evaluate(key,slots,'O-Wmax',field,weight,'high')
                tied=upper(key,slots,field,weight)
                common=upper(key,slots,field,weight,policy)
                detailed=by_stratum(coeff,'O-Wmax',field,'low',weight)
                if not (original>=lower>0 and changed<=highest<=tied<0 and tied<=common):
                    raise ValueError('failed reversal')
                if weight=='component' and not common<0<detailed:
                    raise ValueError('failed shared assignment or stratum check')
                report.append(dict(reader=key,field=field,weight=weight,
                                   actual=original,before_low=lower,after=changed,after_high=highest,
                                   tied_high=tied,common_high=common,component_slot_low=detailed))
    return check0['changed'],report

def read(path=SCENARIO):
    return json.loads(path.read_bytes())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=SCENARIO)
    args=p.parse_args()
    n,values=check(read(args.file))
    print(n,'changed decisions.',n//2,'score-pair swaps. No row-level identity claim.')
    print('The first three columns identify a setting. Remaining columns are differences in points.')
    print(' '.join(values[0]))
    for row in values:
        print(*(f'{100*float(v):.5f}' if isinstance(v,F) else v for v in row.values()))
    print('Exploratory convex-combination certificate, weights (1,1,2)/4 across readers.')
    for f in FIELDS:
        v=by_stratum((1,1,2),'C-M',f,unit='size')
        if v<=0:
            raise ValueError('expected a positive lower bound')
        print('Minimum by size and true slot',f,f'{float(v)*100:.6f}')

if __name__=='__main__':
    main()
