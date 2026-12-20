"""Endpoint movement of the four matched arms, with raw and fixed coefficient sums."""
from collections import Counter,defaultdict
import argparse
import json

import numpy as np
from .rates import DATA,DOMAINS,read,row_effects
from .panels import resample,intervals

NAMES=('B','O','M','C','O-B','M-C')


def sign(v):
    return int(v>1.e-12)-int(v< -1.e-12)


def change(example,field,low):
    scores=dict(row_effects(example,field))
    x,y=[{t:scores[h+'.'+t] for t in NAMES} for h in (low,'n4')]
    difference={t:y[t]-x[t] for t in NAMES}
    stable=all(not sign(difference[t]) for t in ('B','O'))
    gain=stable and sign(x['O-B'])==1 and sign(y['O-B'])==1
    shift=stable and sign(x['M-C'])!=sign(y['M-C'])
    opposed=stable and sign(x['M-C'])*sign(y['M-C'])<0
    indicators=dict(stable=stable,stable_gain=gain,changed=stable and bool(sign(difference['M-C'])),
                    opposed=opposed,shift=shift,gain_shift=gain and shift,gain_opposed=gain and opposed,
                    O_win=sign(difference['O'])>0,O_loss=sign(difference['O'])<0,
                    O_tie=not sign(difference['O']))
    return difference,{k:int(v) for k,v in indicators.items()}


def summary(data,field,settings=('n1','f1')):
    counts={}
    columns={}
    for low in settings:
        tally=Counter()
        rates=defaultdict(list)
        values=defaultdict(list)
        for x in data['examples']:
            scores,flags=change(x,field,low)
            tally.update(flags)
            rates[x['group']].append(flags)
            values[x['group']].append(scores)
        assert tally['O_win']+tally['O_loss']+tally['O_tie']==len(data['examples'])
        assert tally['gain_opposed']<=tally['gain_shift']<=tally['shift']<=tally['changed']<=tally['stable']
        counts[low]=dict(n=len(data['examples']),components=len(rates),totals=dict(tally),
                         rates={k:float(np.mean([np.mean([z[k] for z in g]) for g in rates.values()])) for k in tally},
                         represented={k:sum(any(z[k] for z in g) for g in rates.values()) for k in tally})
        for label in NAMES:
            columns[data['dataset']+'.'+low+'.'+label]=np.array([
                np.mean([z[label] for z in values[i]]) for i in range(data['groups'])])
    return columns,counts


def family(model=3,field='score',combined=True):
    names=[]
    counts={}
    samples=[]
    point=[]
    settings=('n1','f1') if combined else ('n1',)
    for domain,d,seed in zip(DOMAINS,'hcd',np.random.SeedSequence(261216).spawn(3),strict=True):
        data=read(DATA/f'k{d}eval{model}.json.gz')
        assert data['dataset']==domain
        cols,t=summary(data,field,settings)
        counts[domain]=t
        matrix=np.column_stack(list(cols.values()))
        point.extend(matrix.mean(0))
        samples.append(resample(matrix,np.random.default_rng(seed)))
        names.extend(cols)
    assert len(names)==(36 if combined else 18)
    r=intervals(np.asarray(point),np.hstack(samples),names)
    for x in r['scores'].values():
        if 'sim_lo' in x:
            x['radius']=max(abs(x['sim_lo']),abs(x['sim_hi']))
    r['descriptive']=counts
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=int,choices=(3,7),default=3)
    p.add_argument('--exact',action='store_true')
    p.add_argument('--native-only',action='store_true')
    args=p.parse_args()
    print(json.dumps(family(args.model,'exact' if args.exact else 'score',not args.native_only),
                     indent=2,allow_nan=False))
