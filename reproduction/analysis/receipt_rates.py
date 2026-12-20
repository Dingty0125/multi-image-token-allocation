"""Five simultaneous paired contrasts on all 186 CORD training-partition pairs, held for evaluation."""
import argparse
from collections import Counter
from statistics import fmean
import json
import numpy as np
from . import rates,rate_limits
from .panels import resample,intervals
from .inference import signs

DATA=rates.DATA.parent/'receipts'
NAMES=('f1.M-C','n4.M-C','n4-f1.M-C','n1.M-C','n4-n1.M-C')
SEED=261217

def read(path):
    src=rate_limits.read(path)
    assert src['dataset']=='cord' and src['name'] in ('rktrain3','rktrain7')
    assert src['partition']=='train' and src['groups']==186
    assert len(src['examples'])==1488
    equal=set()
    for i in range(186):
        group=src['examples'][i*8:i*8+8]
        assert all(r['group']==i for r in group)
        assert [v['annotated'] for v in group]==[0,1,1,0,1,0,0,1]
        assert len({v['same_total'] for v in group})==1
        for j,v in enumerate(group):
            assert len(v['literal'])==len(v['changes'])==21
            assert v['display']==j//4 and v['prompt']==j%4
            assert set(v['score']+v['exact']+v['fail'])<={0,1}
            assert len(v['fail'])==49
            if v['same_total']:equal.add(i)
    assert len(equal)==2
    return src

def sample(src,**conditions):
    keep=[r for r in src['examples'] if all(r[k]==v for k,v in conditions.items())]
    idx={i:j for j,i in enumerate(sorted({r['group'] for r in keep}))}
    assert keep and len(keep)%len(idx)==0
    return {**src,'groups':len(idx),'examples':[dict(r,group=idx[r['group']]) for r in keep]}

def points(src,metric='score',direction='slot'):
    obj={**src,'examples':[dict(v,slot=v[direction]) for v in src['examples']]}
    averages=rates.report(obj,metric)
    return {t:{u:averages[t+'.'+u] for u in ('B','M','C','O','O-B','M-C')} for t in rates.RATES}

def contrasts(src,metric='score'):
    measurements=rates.means(src,metric)
    matrix=np.column_stack([measurements[t+'.M-C'] for t in ('f1','n4','n1')])
    a,b,c=matrix.T
    return np.column_stack((a,b,b-a,c,b-c))

def family(src,metric='score'):
    mat=contrasts(src,metric)
    dist=resample(mat,np.random.default_rng(SEED))
    out=intervals(mat.mean(0),dist,NAMES)
    out['paired']=signs(mat,NAMES,exact=True)
    out['seed']=SEED
    for j,n in enumerate(NAMES):
        out['scores'][n]['net_count']=int(np.rint(mat[:,j].sum()*8))
        assert abs(out['scores'][n]['est']-out['scores'][n]['net_count']/len(src['examples']))<1.e-12
    out['reversal']={}
    for tag,lo in (('fixed','f1'),('native','n1')):
        keys=(lo+'.M-C','n4.M-C','n4-'+lo+'.M-C')
        x,y,z=(out['scores'][k] for k in keys)
        out['reversal'][tag]=dict(interval=bool(x.get('sim_hi',1)<0 and y.get('sim_lo',-1)>0 and z.get('sim_lo',-2)>0),
             also_flip=bool(x['est']<0 and y['est']>0 and z['est']>0 and all(out['paired'][k]['flip_holm']<.05 for k in keys)))
    return out

def detailed(src):
    count=rate_limits.totals(src)
    ordered=src['examples']
    for k,func in [('route_hits',lambda r:r['slot']==r['annotated']),
                   ('failed_parse',lambda r:sum(r['fail'])),('equal_total',lambda r:int(r['same_total']))]:
        count[k]=sum(map(func,ordered))
    def invalid_items(t):
        return {a:sum(v['fail'][rate_limits.lookup(t,a,v['slot'])] for v in ordered) for a in 'BMCO'}
    counts={t:{} for t in rates.RATES}
    for t in rates.RATES:
        q=counts[t]
        for a in 'BMCO':
            q[a]=sum(v['score'][rate_limits.lookup(t,a,v['slot'])] for v in ordered)
        edges=Counter()
        for row in ordered:
            v=[row['score'][rate_limits.lookup(t,a,row['slot'])] for a in 'MC']
            edges[''.join(map(str,v))]+=1
        q.update(M_only=edges['10'],C_only=edges['01'],both=edges['11'],neither=edges['00'])
        assert q['M']-q['C']==edges['10']-edges['01']
        q['invalid']=invalid_items(t)
    breakdown={k:[points(sample(src,**{k:i})) for i in s]
               for k,s in [('prompt',range(4)),('display',range(2)),('same_total',[False,True])]}
    return dict(primary=family(src),exact=family(src,'exact'),scores=points(src),
                literal=points(src,'exact'),annotated=points(src,direction='annotated'),
                breakdown=breakdown,counts=count,correct=counts,
                censored=rate_limits.report(src),censored_or_first_tie=rate_limits.report(src,flags=('cap','tie')))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json',action='store_true')
    p.add_argument('--model',type=int,choices=(3,7))
    opts=p.parse_args()
    keys=[f'rktrain{opts.model}.json.gz'] if opts.model else ['rktrain3.json.gz','rktrain7.json.gz']
    files=[DATA/f for f in keys if (DATA/f).is_file()]
    if not files:raise FileNotFoundError(DATA)
    for path in files:
        src=read(path)
        out=detailed(src)
        if opts.json:
            print(json.dumps({src['name']:out},allow_nan=False))
            continue
        print(src['name'],out['counts'])
        print('Rate, correct B M C O, M-only, C-only')
        for tag,c in out['correct'].items():
            print(tag,*(c[key] for key in ('B','M','C','O','M_only','C_only')))
        for key in ('primary','exact'):
            r=out[key]
            print(key,'points, simultaneous 95% intervals and Holm-corrected sign-flip p')
            for name,v in r['scores'].items():
                margin=[round(v[t]*100,3) if t in v else None for t in ('est','sim_lo','sim_hi')]
                print(name,*margin,r['paired'][name]['flip_holm'])
            print(r['reversal'])

if __name__=='__main__':main()
