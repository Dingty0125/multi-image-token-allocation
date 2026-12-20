"""Check the extent to which retrieval accuracy can certify an ordering.

The reported reader scores use the actual preview. The two binary assignments
are outcome-dependent proofs of feasibility on a fixed table. They must never
be used for prediction. All checks here use the Python standard library.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import argparse
import json
from .grids import DATA,load
from .preview import replay

KEYS = ('mppeval3','mppeval7','mppevals')
EFFECTS = ('O-B','O-M','C-M','O-C','O-Wmax')
TABLES = ('score','strict','exact')
WITNESS = DATA.parent/'assignments.json'

@lru_cache(maxsize=None)
def dataset():
    data = {k:load(DATA/(k+'.json.gz'))['examples'] for k in KEYS}
    reference = data[KEYS[0]]
    for r in data.values():
        for a,b in zip(reference,r,strict=True):
            for k in ('input_group','slot','annotated','group','display','iteration'):
                if a[k]!=b[k]:
                    raise ValueError('unmatched inputs or decisions')
    if [r['slot'] for r in reference]!=replay():
        raise ValueError('incorrect real preview')
    return data

@lru_cache(maxsize=None)
def weight_map():
    rows = dataset()[KEYS[0]]
    counts = Counter(r['group'] for r in rows)
    mix = [F(1,len(counts)*counts[r['group']]) for r in rows]
    assert sum(mix)==1
    return {'component':mix,'row':[F(1,len(rows))]*len(rows)}

def real_slots():
    return [r['slot'] for r in dataset()[KEYS[0]]]

def profile(slots):
    rows = dataset()[KEYS[0]]
    if len(rows)!=len(slots) or not all(type(d) is int and d in (0,1) for d in slots):
        raise ValueError('one binary decision per document question')
    counts=Counter(r['group'] for r in rows)
    byinput={}
    raw,mix,by_size,errors=Counter(),Counter(),Counter(),Counter()
    for r,d,w in zip(rows,slots,weight_map()['component'],strict=True):
        if byinput.setdefault(r['input_group'],d)!=d:
            raise ValueError('two outcomes for the same reader input')
        y=r['annotated']
        size=counts[r['group']]
        raw[y,d]+=1
        mix[y,d]+=w
        by_size[size,y,d]+=1
        if y!=d:
            errors[size]+=1
    return dict(raw=raw,mix=mix,errors=errors,by_size=by_size,weighted_error=mix[0,1]+mix[1,0])

@lru_cache(maxsize=None)
def number(x):
    # Use the exact recorded decimal. No tolerance is needed for a sign check.
    return F(str(x))

def one(row,d,effect,field='score',cap='observed'):
    if effect not in EFFECTS or field not in TABLES or cap not in ('observed','low','high'):
        raise ValueError('unknown comparison')
    indices = {'B':4,'M':3 if d else 5,'C':1 if d else 7,'O':0 if d else 8,
               'Wmax':(3,4,5,11,12)}
    def get(t,lower):
        if isinstance(t,tuple):
            return max(get(j,lower) for j in t)
        if cap!='observed' and row['cap'][t]:
            return F(0 if lower else 1)
        return number(row[field][t])
    p,q = effect.split('-')
    return get(indices[p],cap=='low')-get(indices[q],cap=='high')

@lru_cache(maxsize=128)
def pairs(key,effect,field='score',cap='observed'):
    return tuple((one(r,r['annotated'],effect,field,cap),
                  one(r,1-r['annotated'],effect,field,cap)) for r in dataset()[key])

def evaluate(key,slots,effect,field='score',weight='component',cap='observed'):
    data=pairs(key,effect,field,cap)
    return sum(w*v[d^r['annotated']] for w,v,d,r in
               zip(weight_map()[weight],data,slots,dataset()[key],strict=True))

def bound(values,weights,budget):
    """Minimum over fractional error placements, and the break-even accuracy.

    A term with slope <= 0 never helps the adversary under an upper bound
    on the error rate. 'threshold' is None if no accuracy guarantees a
    positive margin, or negative one for an unconditional positive margin.
    """
    if len(values)!=len(weights) or any(w<=0 for w in weights) or sum(weights)!=1 or not 0<=budget<=1:
        raise ValueError('invalid record weights or error rate')
    base=sum(w*t for w,(t,f) in zip(weights,values))
    worst=base
    deltas=sorted(((t-f,w) for w,(t,f) in zip(weights,values) if t>f),reverse=True)
    remaining=budget
    s=base
    spent=F(0)
    threshold=None if base<=0 else F(-1)
    for loss,cost in deltas:
        spend=min(cost,remaining)
        worst-=loss*spend
        remaining-=spend
        if s>0 and loss*cost>=s:
            threshold=1-spent-s/loss
        s-=loss*cost
        spent+=cost
    return base,worst,threshold

def placement(key,effect,field='score',cap='observed'):
    """Bounds conditional on the observed weighted, component or total error counts."""
    rows=dataset()[key]
    data=pairs(key,effect,field,cap)
    w=weight_map()['component']
    missed=Counter()
    losses=defaultdict(list)
    for r,s,(t,f) in zip(rows,w,data,strict=True):
        missed[r['group']]+=int(r['annotated']!=r['slot'])
        losses[r['group']].append(s*(t-f))
    epsilon=profile(real_slots())['weighted_error']
    base,worst,threshold=bound(data,w,epsilon)
    all_losses=sorted((d for values in losses.values() for d in values),reverse=True)
    loss=sum(sum(sorted((x for x in values if x>0),reverse=True)[:missed[uid]])
             for uid,values in losses.items())
    by_count=base-sum(all_losses[:sum(missed.values())])
    actual=evaluate(key,real_slots(),effect,field,'component',cap)
    assert min(by_count,base)<=actual and worst<=base-loss<=actual
    return dict(actual=actual,annotated=base,weighted=worst,
                same_count=by_count,per_component=base-loss,threshold=threshold)

def certify(label,slots):
    before=profile(real_slots())
    now=profile(slots)
    if label not in ('menu','joint'):
        raise ValueError('unknown witness type')
    for k in ('raw','mix','errors','weighted_error'):
        if before[k]!=now[k]:
            raise ValueError('changed retrieval metric '+k)
    if label=='menu' and before['by_size']!=now['by_size']:
        raise ValueError('changed conditional confusion matrix')
    margins=[]
    original_min=[]
    facts=[]
    for key in KEYS:
        if label=='joint':
            opts=[(k,'score','component','observed') for k in ('C-M','O-Wmax')]
        else:
            opts=[('O-Wmax',field,weight,'high') for field in ('score','strict')
                  for weight in ('component','row')]
        for k,field,weight,cap in opts:
            high=evaluate(key,slots,k,field,weight,cap)
            original=evaluate(key,real_slots(),k,field,weight,'low' if cap=='high' else 'observed')
            original_min.append(original)
            if not high<0<original:
                raise ValueError((label,key,k,field,weight,cap,float(high),float(original)))
            margins.append(-high)
            facts.append((key,k,field,weight,cap,high))
    return dict(minimum=min(margins),original_min=min(original_min),changed=sum(d!=a for d,a in zip(slots,real_slots())),facts=facts)

def witnesses(path=WITNESS):
    obj=json.loads(path.read_bytes())
    assert set(obj)=={'menu','joint'}
    return {k:[int(t) for t in value] for k,value in obj.items()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field',default='score',choices=TABLES)
    parser.add_argument('--cap',default='observed',choices=('observed','low','high'))
    parser.add_argument('--certificates',type=Path,default=WITNESS)
    a=parser.parse_args()
    print('Actual preview',dict(profile(real_slots())['raw']))
    print('All figures × 100. Bounds concern this finite set of responses.')
    print('Reader       Difference   Actual  Annotated  Weighted  ErrorCount  PerCluster   Threshold')
    for key in KEYS:
        for contrast in EFFECTS:
            vals=placement(key,contrast,a.field,a.cap)
            def cell(k,v):
                if v is None:
                    return '  impossible'
                if k=='threshold' and v==-1:
                    return '      always'
                return f'{float(100*v):10.3f}'
            print(f'{key:<12} {contrast:>7}',*(cell(k,v) for k,v in vals.items()))
    for label,slots in witnesses(a.certificates).items():
        check=certify(label,slots)
        print('Verified outcome-dependent assignment',label,'changed decisions',check['changed'],
              'original minimum',round(float(100*check['original_min']),4),
              'reversal minimum',round(float(100*check['minimum']),4))
        for k in KEYS:
            values=[float(100*evaluate(k,slots,t,a.field,'component',a.cap)) for t in EFFECTS]
            print(k,' '.join(f'{t} {v:.3f}' for t,v in zip(EFFECTS,values)))

if __name__=='__main__':
    main()
