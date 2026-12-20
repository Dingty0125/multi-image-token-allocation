"""Simultaneous contrasts for three fixed masks on the observed chart probes."""
import argparse
import json
from .orders import DATA,read,row_values,grouped,intervals,transition,aggregate

SETS={'D':('O','RD','C'),'E':('M','RE','B'),'V':('VM','RV','V')}
PAIRS={k:(z,x) for k,(x,y,z) in SETS.items()}
PAIRS.update(SD=('SD','O'),B=('B','O'))
SWAPS=('gapU','gapR','swing','mean','switch')
CHECKS=('UU','UR','RU','RR','both','avg')
FAMILY=tuple(k+'.'+v for k in SETS for v in SWAPS)+tuple(k+'.'+v for k in PAIRS for v in CHECKS)

def compute(obj,r,field):
    x=row_values(obj,r,field)
    out={}
    for mask,(used,reflected,neutral) in SETS.items():
        a=x['gap.'+used]
        b=x['gap.'+reflected]
        swing=a-b
        change=int(swing==2)-int(swing==-2)
        average=x['avg.'+used]-x['avg.'+reflected]
        for j,t in zip(SWAPS,(a,b,swing,average,change),strict=True):
            out[mask+'.'+j]=t
    for tag,(a,b) in PAIRS.items():
        comp=[x[p+'.'+a]-x[q+'.'+b] for p in ('first','second') for q in ('first','second')]
        comp+=[x[p+'.'+a]-x[p+'.'+b] for p in ('both','avg')]
        for j,t in zip(CHECKS,comp,strict=True):
            out[tag+'.'+j]=t
    return out

def min_change(values):
    # min(a0,a1)-min(b0,b1) = min_i max_j (a_i-b_j).
    a,b,c,d=values
    return min(max(a,b),max(c,d))

def region(a,b):
    # Lower bound on the gain at a shared mix with first-slot probability p.
    if max(a,b)<=0:
        return {}
    if min(a,b)>0:
        return dict(lower=0.,upper=1.,left_closed=True,right_closed=True)
    q=b/(b-a)
    return dict(lower=q if a>b else 0.,upper=q if a<b else 1.,left_closed=a<b,right_closed=a>b)

def bound(scores,tag):
    q=[scores[tag+'.'+k] for k in CHECKS[:4]]
    lo=[v.get('sim_lo',-1.) for v in q]
    hi=[v.get('sim_hi',1.) for v in q]
    return dict(est=min_change([v['est'] for v in q]),sim_lo=min_change(lo),sim_hi=min_change(hi),
                advantage_at=region(lo[0],lo[-1]))

def evaluate(obj,field='score'):
    if obj['reader']!='early' or obj['corpus']!='charts':
        raise ValueError('only for the paired observed-quota probes')
    rows=[compute(obj,r,field) for r in obj['examples']]
    assert all(len(r)==len(FAMILY)==45 for r in rows)
    tables={}
    for k,(a,b,c) in SETS.items():
        tables[k+'.U-to-R']=transition(obj,a,b,field)
    for k,(a,b) in PAIRS.items():
        tables[k+'.before-to-after']=transition(obj,b,a,field)
    result=intervals(FAMILY,grouped(obj,rows),True,True)
    result['tables']=tables
    result['bounds']={k:bound(result['scores'],k) for k in PAIRS}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='*')
    p.add_argument('--exact',action='store_true')
    p.add_argument('--json',action='store_true')
    a=p.parse_args()
    field='exact' if a.exact else 'score'
    paths=[DATA/(k+'.json.gz') for k in a.keys] or sorted(DATA.glob('obtest*.json.gz'))
    results={}
    for path in paths:
        obj=read(path)
        res=evaluate(obj,field)
        results[obj['name']]=res
        if a.json:
            continue
        print(obj['name'],field,'gap = second minus first, in points')
        for k in SETS:
            table=res['tables'][k+'.U-to-R']
            print(k,'unmodified and reflected gaps. Transitions from second-only to first-only and inverse')
            for j in SWAPS[:3]:
                s=res['scores'][k+'.'+j]
                print(j,*(round(s[n]*100,3) for n in ('est','sim_lo','sim_hi') if n in s))
            print(table[2][1],table[1][2])
        print('Changes in minimum slot mean with simultaneous intervals, and in both-order accuracy')
        for k,t in res['bounds'].items():
            both=res['scores'][k+'.both']
            print(k,*(round(z[n]*100,3) for z in (t,both) for n in ('est','sim_lo','sim_hi') if n in z))
    if a.json:
        print(json.dumps(results,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
