"""Response to four different allocation ratios on the same paired CORD requests."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from .panels import resample,intervals
from .inference import holm

DATA=Path(__file__).resolve().parents[1]/'data'/'strength'
LEVELS=('f1','n1','n4')
SHARES=(10,12,14,15)
RATIO=('5:3','3:1','7:1','15:1')
FIELDS=('score','exact','cap','tie','any_tie','fail')
METRICS=FIELDS[:2]
CHECKS=('string','score','exact')


def columns():
    out=[]
    for e in LEVELS:
        out.append(e+'.B')
        out.extend(f'{e}.{arm}{q}.{d}' for q in SHARES for d in [0,1] for arm in 'MCO')
    assert len(set(out))==len(out)==75
    return out


def selected(d):
    return [k for k in columns() if k.endswith('.B') or k.endswith('.'+str(d))]


def overlap():
    return [k for k in columns() if k.endswith('.B') or '14.' in k]


def validate(src):
    assert src['name'] in ('skytrain3','skytrain7') and src['partition']=='train'
    assert src['dataset']=='cord' and src['groups']==186
    assert src['columns']==columns() and src['overlap']==overlap()
    assert len(src['examples'])==1488
    equal=set()
    for i,r in enumerate(src['examples']):
        assert r['group']==i//8 and r['display']==(i//4)%2 and r['prompt']==i%4
        assert r['slot'] in [0,1] and r['annotated']==(i//4%2)^(i//2%2)^(i%2)
        assert r['same_total']==src['examples'][i//8*8]['same_total']
        if r['same_total']:equal.add(i//8)
        for name in FIELDS:
            assert len(r[name])==75 and set(r[name])<={0,1}
        assert all(a<=b for a,b in zip(r['tie'],r['any_tie']))
        for name in CHECKS:
            assert len(r['drift'][name])==21 and set(r['drift'][name])<={0,1}
        assert all(max(x,y)<=z for x,y,z in zip(*(r['drift'][k] for k in ['score','exact','string'])))
    assert len(equal)==2
    return src


def read(path):
    return validate(json.loads(gzip.decompress(path.read_bytes())))


def subset(src,field,previous=False):
    # Use the fixed 3B decision for both readers. Never condition on its correctness.
    rows=src['examples']
    x=np.array([r[field] for r in rows],np.int16)
    col=columns()
    if previous:
        assert field in METRICS
        x[:,[col.index(k) for k in overlap()]]^=np.array([r['drift'][field] for r in rows],np.int16)
    order=np.array([[col.index(k) for k in selected(d)] for d in [0,1]])
    return np.take_along_axis(x,order[[r['slot'] for r in rows]],axis=1)


def families():
    # Represent each planned estimate as a linear combination of the 39 unique selected outputs.
    # Combine coefficients before constructing any flag bounds.
    keys=[k if k.endswith('.B') else k[:-2] for k in selected(0)]
    assert len(set(keys))==39
    a=dict(zip(keys,np.eye(len(keys),dtype=np.int16)))
    primary={}
    extra={}
    def D(e,m,c):
        return a[f'{e}.M{m}']-a[f'{e}.C{c}']
    def three(prefix,low,high):
        for tag,value in zip(['f1','n4','n4-f1'],[low,high,high-low]):
            extra[prefix+'.'+tag]=value
    for q in SHARES:
        v,w,y=[D(e,q,q) for e in LEVELS]
        for tag,z in zip(('f1','n4','n4-f1','n1','n4-n1'),(v,y,y-v,w,y-w)):
            primary[f'q{q}.D.{tag}']=z
        for e in LEVELS:
            extra[f'q{q}.G.{e}']=a[f'{e}.O{q}']-a[e+'.B']
    for p,q in zip(SHARES,SHARES[1:]):
        three(f'q{q}-q{p}.D',*(D(e,q,q)-D(e,p,p) for e in ['f1','n4']))
    for m,c in [(12,14),(14,12)]:
        three(f'M{m}-C{c}',*(D(e,m,c) for e in ['f1','n4']))
    assert len(primary)==20 and len(extra)==27
    return a,primary,extra


def ranges(values,flags,coeff):
    """Vary each flagged binary grade freely. Shared grade terms have already cancelled."""
    low=(values*(~flags))@coeff+flags@np.minimum(coeff,0)
    high=(values*(~flags))@coeff+flags@np.maximum(coeff,0)
    return np.column_stack([low.mean(0),high.mean(0)])


def flip(matrix,names,seed,n_draws=99999):
    # Work in multiples of one eighth and flip complete receipt pairs together.
    units=np.rint(8*matrix).astype(np.float64)
    assert np.array_equal(units,8*matrix)
    target=abs(units.sum(0))
    g=np.random.default_rng(seed)
    count=np.ones(len(names),dtype=np.int64)
    for start in range(0,n_draws,500):
        signs=g.integers(2,size=(min(500,n_draws-start),len(units)))*2-1
        count+=(np.abs(signs@units)>=target).sum(0)
    raw=dict(zip(names,(count/(n_draws+1)).tolist()))
    return dict(p=raw,holm=holm(raw),draws=n_draws,seed=seed)


def assess(src,metric,supplement=False,permutations=True):
    plan=families()[1+int(supplement)]
    names=list(plan)
    coeff=np.stack(list(plan.values()),axis=1)
    v=subset(src,metric)
    scores=v@coeff
    mat=scores.reshape(src['groups'],8,len(names)).mean(1)
    seed=261226+int(supplement)
    draws=resample(mat,np.random.default_rng(seed))
    if np.all(np.ptp(mat,axis=0)==0):
        out=dict(critical=None,scores={k:dict(est=float(w),se=0.) for k,w in zip(names,mat[0])},
                 draws=len(draws),simultaneous=names)
    else:
        out=intervals(mat.mean(0),draws,names)
    out['seed']=seed
    if permutations:out['sign_flip']=flip(mat,names,seed+2)
    capped=subset(src,'cap').astype(bool)
    bounds={name:ranges(v,flags,coeff) for name,flags in (
        ('cap',capped),('cap_or_first_tie',capped|(subset(src,'tie')>0)),
        ('cap_or_any_tie',capped|(subset(src,'any_tie')>0)))}
    for j,k in enumerate(names):
        row=out['scores'][k]
        row['net_count']=int(scores[:,j].sum())
        row['bounds']={name:pair[j].tolist() for name,pair in bounds.items()}
        assert all(x<=row['est']+1e-12 and y>=row['est']-1e-12 for x,y in row['bounds'].values())
        if np.ptp(mat[:,j])==0:assert 'sim_hi' not in row
    def test(prefix,lo):
        keys=[prefix+'.'+e for e in (lo,'n4','n4-'+lo)]
        x,y,z=[out['scores'][k] for k in keys]
        ok=x.get('sim_hi',1)<0 and y.get('sim_lo',-1)>0 and z.get('sim_lo',-1)>0
        return bool(ok)
    if supplement:
        checks={key:test(key,'f1') for key in ('M12-C14','M14-C12')}
        out.update(reversal=checks,relax_either=all(checks.values()))
    else:
        checks={name:{kind:test(f'q{q}.D',lo) for kind,lo in [('fixed','f1'),('native','n1')]}
                for q,name in zip(SHARES,RATIO)}
        out.update(reversal=checks,joint=all(checks[k]['fixed'] for k in ('3:1','7:1')))
    return out


def summary(src,metric):
    selected_values=subset(src,metric)
    v=selected_values.mean(0)
    old=subset(src,metric,previous=True).mean(0)
    a=families()[0]
    out={};calibration={};single={}
    for e in LEVELS:
        out[e]={}
        for q,name in zip(SHARES,RATIO):
            weights=[a[e+'.B']]+[a[f'{e}.{key}{q}'] for key in 'MCO']
            b,m,c,o=[float(v@u) for u in weights]
            out[e][name]=dict(B=b,M=m,C=c,O=o,D=m-c,G=o-b,weight=m-b,sites=c-b,interaction=o-m-c+b)
            if q==14:
                rb,rm,rc,ro=[float(old@u) for u in weights]
                calibration[e]=dict(B=b-rb,M=m-rm,C=c-rc,O=o-ro,D=(m-c)-(rm-rc),G=(o-b)-(ro-rb))
        single[e]={z:out[e]['7:1'][z]-out[e]['3:1'][z] for z in 'MC'}
    calibration['changes']={k:{z:calibration['n4'][z]-calibration[k][z] for z in 'DG'} for k in ('f1','n1')}
    return dict(points=out,single=single,new_minus_old=calibration)


def report(src,permutations=True):
    rows=src['examples']
    counts={key:sum(sum(r[key]) for r in rows) for key in FIELDS}
    counts.update(generations=len(rows)*75,calibration=len(rows)*21,
                  hits=sum(v['slot']==v['annotated'] for v in rows))
    drift={key:sum(sum(r['drift'][key]) for r in rows) for key in CHECKS}
    out=dict(counts=counts,drift=drift,groups=src['groups'],requests=len(rows))
    for name in METRICS:
        out[name]=dict(**summary(src,name),primary=assess(src,name,False,permutations),
                       secondary=assess(src,name,True,permutations))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=('skytrain3','skytrain7'))
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    for key in args.keys:
        results=report(read(DATA/(key+'.json.gz')))
        if args.json:
            print(json.dumps({key:results},allow_nan=False))
            continue
        print(key,results['counts'],results['drift'])
        for grade in METRICS:
            a=results[grade]
            print(grade,a['primary']['joint'],a['primary']['reversal'],a['secondary']['reversal'])
            for k,o in a['primary']['scores'].items():
                print(k,*(round(o[t]*100,3) if t in o else None for t in ('est','sim_lo','sim_hi')))


if __name__=='__main__':main()
