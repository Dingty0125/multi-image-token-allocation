"""Where do the extra errors go when one source gains locations? See SIDES.md."""
from argparse import ArgumentParser
import gzip
import json
import numpy as np
from . import sides
from .panels import resample, intervals
from .route_envelope import limits

DATA=sides.DATA.parent/'rivals'
DOMAINS=('photo','cord')
KEYS=tuple('sd'+k+'eval'+m for k in 'hc' for m in '37')
CATEGORIES='TRU'
# The difference before minus after has the four components loss, r, u, r minus u.
BASIS=np.array(((1,0,0,0),(0,-1,0,-1),(0,0,-1,1)),dtype=np.int32)
TERMS=('loss','r','u','r-u')
WIDTHS=('84','336')
CHOICES=('even','target','reduction')
SEED=261231


def read(key,path=None):
    if key not in KEYS:raise KeyError(key)
    with gzip.open(path or DATA/(key+'.json.gz'),'rt',encoding='utf8') as f:
        v=json.load(f)
    original=sides.read(sides.DATA/(key+'.json.gz'))
    assert v['name']==key==original['name'] and v['dataset']==original['dataset'] in DOMAINS
    assert (v['levels'],v['mass'])==(original['levels'],original['mass'])
    assert v['groups']==original['groups'] and len(v['rows'])==8*v['groups']
    for i,(x,r) in enumerate(zip(v['rows'],original['examples'],strict=True)):
        assert x['group']==r['group']==i//8 and x['position']==i%8
        assert x['slot']==r['slot'] and x['annotated']==r['annotated']==((i//4)^(i//2)^i)&1
        for field in ('score','exact'):
            s=x[field]
            assert len(s)==16 and set(s)<=set(CATEGORIES)
            assert [int(c=='T') for c in s]==r[field]
        assert x['tie']==r['tie'] and x['cap']==r['cap']
    return v


def records(rows,field):
    z=np.asarray([[CATEGORIES.index(c) for c in r[field]] for r in rows],dtype=int)
    assert z.shape==(len(rows),16)
    a=z.reshape(-1,4,2,2)
    flags=np.asarray([[u or t for u,t in zip(r['cap'],r['tie'],strict=True)]
                      for r in rows],dtype=bool).reshape(a.shape)
    return a,flags


def cube(a,flags):
    # row, layout, displayed orientation, weight, statistic
    values=BASIS[a]
    lower=np.where(flags[...,None],BASIS.min(axis=0),values)
    upper=np.where(flags[...,None],BASIS.max(axis=0),values)
    # LL -> LH and HL -> HH. The two conditions keep selected counts fixed.
    center=values[:,:2]-values[:,2:]
    lo=lower[:,:2]-upper[:,2:]
    hi=upper[:,:2]-lower[:,2:]
    def include(x,y):
        return np.concatenate((x,x[:,:,:,0:1]-y[:,:,:,1:2]),axis=3)
    v=include(center,center)
    assert np.all(v[...,0]==v[...,1]+v[...,2])
    assert np.all(v[...,3]==v[...,1]-v[...,2])
    # row, orientation, selected count, coefficient setting, statistic, bound
    result=np.stack([include(lo,hi),v,include(hi,lo)],axis=-1).swapaxes(1,2)
    assert np.all(result[...,0]<=result[...,1]) and np.all(result[...,1]<=result[...,2])
    return result


def summarize(v,field='score'):
    rows=v['rows']
    n=len(rows)
    slots=np.asarray([x['slot'] for x in rows])
    truth=np.asarray([x['annotated'] for x in rows])
    assert n==v['groups']*8 and np.all((slots==0)|(slots==1)) and np.all((truth==0)|(truth==1))
    errors=int(np.sum(slots!=truth))
    a,flags=records(rows,field)
    result=cube(a,flags)
    sel=np.arange(n)
    observed=result[sel,slots]
    fixed=a[sel,:,slots]
    counts={}
    perturb={}
    paired={}
    for i,w in enumerate(WIDTHS):
        for j,setting in enumerate(CHOICES):
            label=w+'.'+setting
            if j<2:
                before,after=(fixed[:,p,j] for p in (i,i+2))
                cells=np.bincount(before*3+after,minlength=9).reshape(3,3)
                assert cells.sum()==n
                totals=(cells.sum(1)-cells.sum(0))@BASIS
                assert np.array_equal(totals,observed[:,i,j,:,1].sum(axis=0))
                counts[label]=cells.tolist()
            for t,term in enumerate(TERMS):
                name=label+'.'+term
                col=result[:,:,i,j,t]
                actual=observed[:,i,j,t]
                paired[name]=actual[:,1].reshape(-1,8).mean(axis=1)
                fixed_low,estimate,fixed_high=actual.sum(0)/n
                good,bad=col[sel,truth],col[sel,1-truth]
                low=limits(good[:,0],bad[:,0],errors)['upto'][0]/n
                high=limits(good[:,2],bad[:,2],errors)['upto'][1]/n
                assert low<=fixed_low<=estimate<=fixed_high<=high
                perturb[name]=dict(observed=float(estimate),flags=[float(fixed_low),float(fixed_high)],
                                   flags_misses=[low,high])
    assert len(paired)==24
    return dict(n=n,groups=v['groups'],misses=errors,all_flags=int(flags.sum()),
                used_flags=int(flags[sel,:,slots].sum()),tables=counts,bounds=perturb),paired


def joint(field='score'):
    names=[]
    samples=[]
    means=[]
    meta={}
    rules={}
    for d,seed in zip(DOMAINS,np.random.SeedSequence(SEED).spawn(2),strict=True):
        columns=[]
        joint_rows=None
        for key in KEYS:
            if ('photo' if key[2]=='h' else 'cord')!=d:continue
            v=read(key)
            assert v['dataset']==d
            index=[tuple(row[x] for x in ('group','position','slot','annotated')) for row in v['rows']]
            if joint_rows is not None:assert joint_rows==index
            joint_rows=index
            meta[key],points=summarize(v,field)
            for label,values in points.items():
                names.append(key+'.'+label)
                means.append(float(values.mean()))
                columns.append(values)
        samples.append(resample(np.column_stack(columns),np.random.default_rng(seed)))
    assert len(names)==96
    stats=intervals(np.asarray(means),np.hstack(samples),names)
    for k in KEYS:
        def positive(term):
            return stats['scores'][k+'.336.'+term].get('sim_lo',0)>0
        tests={t:positive(t) for t in ('even.loss','even.r-u','reduction.loss','reduction.r')}
        rules[k]=dict(checks=tests,all=all(tests.values()))
    return dict(metric=field,seed=SEED,family=stats,panels=meta,criteria=rules,
                photos_pass=all(rules['sdheval'+m]['all'] for m in '37'))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--exact',action='store_true')
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    result=joint('exact' if args.exact else 'score')
    if args.full:
        print(json.dumps(result,allow_nan=False,sort_keys=True))
    else:
        print('Photo criteria',result['photos_pass'])
        for key,entry in result['criteria'].items():
            print(key,entry)
        for name,p in result['family']['scores'].items():
            print(name,*[round(p[c]*100,3) if c in p else None for c in ('est','sim_lo','sim_hi')])


if __name__=='__main__':
    main()
