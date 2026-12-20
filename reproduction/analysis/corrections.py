"""Recompute the effect of positive key-weight corrections at fixed retained positions."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from .panels import resample,intervals
from .inference import signs

DATA=Path(__file__).resolve().parents[1]/'data'/'corrections'
LABELS=('O','C','G','P','S','SQ','SP','L','LQ','LP')
DIFF=('O-C','G-P','SQ-SP','LQ-LP','G-O','P-C','S-G','L-G','SQ-G','SP-P','S-SQ','L-LQ')
COHORTS={'h':('photo',136,4),'c':('cord',36,4),'q':('charts',399,2)}
KEYS=tuple('u2'+d+('test' if d=='q' else 'eval')+m for d in COHORTS for m in '37')


def family(chart):
    return [t+'.'+x for t in (('gap','avg') if chart else ('correct','margin')) for x in DIFF]


def validate(out):
    key=out['name']
    assert key in KEYS and out['columns']==list(LABELS)
    dataset,n,h=COHORTS[key[2]]
    assert out['groups']==n and out['dataset']==dataset
    chart=dataset=='charts'
    assert len(out['examples'])==2*n*h
    for i,r in enumerate(out['examples']):
        a,b=divmod(i,2*h)
        f,j=divmod(b,h)
        assert (r['group'],r['display'],r['request'])==(a,f,j)
        assert r['annotated']==(f^j if chart else f^(j//2)^(j%2))
        assert (r['slot'] is None if chart else r['slot'] in (0,1))
        for k in (['score','exact','cap','tie']+([] if chart else ['other'])):
            assert len(r[k])==10 and set(r[k])<={0,1}
        assert chart or all(x+y<=1 for x,y in zip(r['score'],r['other']))
        assert 0<=r['cross']<=1 and 0<=r['cross_fraction']<=1
        assert len(r['share'])==10 and all(0<q<1 for q in r['share'])
        assert sum(r['counts'])==(r['n'] if chart else 288) and min(r['counts'])>0
        for m,x in zip(LABELS,r['share']):
            if m in ('O','G','SQ','LQ'):assert abs(x-r['counts'][r['annotated']]/sum(r['counts']))<1.e-10
            if m in ('C','P','SP','LP'):assert abs(x-.5)<1.e-10
        for v in r['drift'].values():assert len(v)==2 and set(v)<={0,1}
        assert set(r['drift'])=={'string','score','exact'}
    return out


def read(path):
    out=validate(json.loads(gzip.decompress(path.read_bytes())))
    assert path.name==out['name']+'.json.gz'
    return out


def matrix(out):
    n=out['groups']
    chart=out['dataset']=='charts'
    def collect(key):
        return np.asarray([r[key] for r in out['examples']]).reshape(n,-1,10)
    col={}
    for k in ('cross','cross_fraction'):
        col[k]=np.array([v[k] for v in out['examples']]).reshape(n,-1).mean(1)
    score=collect('score')
    share=collect('share')
    exact=collect('exact')
    if chart:
        order=np.array([r['annotated'] for r in out['examples']]).reshape(n,-1)
        assert (order.sum(1)==2).all()
        first=score[order==0].reshape(n,2,10).mean(1)
        second=score[order==1].reshape(n,2,10).mean(1)
        coef=dict(gap=second-first,first=first,second=second,avg=score.mean(1))
    else:
        coef=dict(correct=score.mean(1),margin=(score-collect('other')).mean(1))
    coef.update(source_share=share.mean(1),strict=exact.mean(1))
    for k,z in coef.items():
        for name,v in zip(LABELS,z.T):col[k+'.'+name]=v
    for name in family(chart):
        axis,pair=name.split('.')
        left,right=pair.split('-')
        col[name]=col[axis+'.'+left]-col[axis+'.'+right]
    return col


def report(out,permutations=True):
    cols=matrix(out)
    tests=family(out['dataset']=='charts')
    v=np.column_stack([cols[t] for t in tests])
    assert np.array_equal(np.rint(8*v),8*v)
    if np.any(np.ptp(v,axis=0)>0):
        result=intervals(v.mean(0),resample(v,np.random.default_rng(261216)),tests)
    else:
        result=dict(critical=None,scores={k:dict(est=float(a),se=0.) for k,a in zip(tests,v[0])},
                    simultaneous=tests,draws=0)
    result.update(seed=261216,means={k:float(z.mean()) for k,z in cols.items()},
                  name=out['name'],groups=out['groups'],dataset=out['dataset'])
    if permutations:result['paired_sign']=signs(v,tests,exact=True)
    result['drift']={k:sum(sum(x['drift'][k]) for x in out['examples']) for k in ['score','exact','string']}
    result['flags']={k:sum(sum(x[k]) for x in out['examples']) for k in ['cap','tie']}
    result['drift']['comparisons']=2*len(out['examples'])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--graded',type=Path,default=DATA.parent)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    for key in args.keys:
        result=report(read(args.graded/DATA.name/(key+'.json.gz')))
        if args.json:
            print(json.dumps(result,indent=2))
            continue
        print(key,result['groups'],result['drift'])
        for k,v in result['scores'].items():
            print(k,*(round(100*v[x],3) if x in v else None for x in ('est','sim_lo','sim_hi')))

if __name__=='__main__':
    main()
