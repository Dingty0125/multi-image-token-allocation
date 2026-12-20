"""Compare a fixed 7:1 action to best-on-each-request alternatives on the other axis."""
from argparse import ArgumentParser
import json
import numpy as np
from . import assignment, choices, rate_limits, strength
from .panels import intervals,resample

LEVELS=('f1','n1','n4')
TERMS=('C-UM','M-UC','UC-UM','O-UM','O-UC')
MEANS=('B','C','M','O','UC','UM','UC_noB','UM_noB')
SEED=270102


def indexes(columns,level,wide):
    if columns==strength.columns():
        qs=strength.SHARES if wide else (14,)
        labels=[level+'.B']
        for arm in 'MC':
            labels.extend(f'{level}.{arm}{q}.{d}' for q in qs for d in (0,1))
        labels.extend(f'{level}.O14.{d}' for d in (0,1))
        places=[columns.index(name) for name in labels]
        index=2*qs.index(14)
    else:
        assert columns==list(rate_limits.ARMS) and not wide
        places=[rate_limits.lookup(level,arm,d) for arm in 'BMCO' for d in (0,1) if arm!='B' or not d]
        index=0
    assert len(places)==len(set(places))==(19 if wide else 7)
    return places,index


def difference(u,v):
    return u-v[:,::-1]


def bounds(v,flags,slot,anchor=0):
    # Order B, all M actions, all C actions, the two O directions at 7:1.
    v=np.asarray(v,float)
    flagged=np.asarray(flags,dtype=bool)
    assert v.shape==flagged.shape and v.ndim==2 and v.shape[1] in (7,19)
    n=len(v)
    q=(v.shape[1]-3)//2
    assert q in (2,8) and anchor==(0 if q==2 else 4)
    assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1
    d=np.asarray(slot)
    assert d.shape==(n,) and np.all((d==0)|(d==1))
    a=np.stack((np.where(flagged,0,v),v,np.where(flagged,1,v)),axis=-1)
    b=a[:,0]
    ix=np.arange(n)
    m=a[ix,1+anchor+d]
    c=a[ix,1+q+anchor+d]
    o=a[ix,1+2*q+d]
    best_m=a[:,1:1+q].max(axis=1)
    best_c=a[:,1+q:1+2*q].max(axis=1)
    uc=np.maximum(b,best_c)
    um=np.maximum(b,best_m)
    assert np.all(c<=uc) and np.all(m<=um)
    # B occurs in both sets. For fixed c0,m0, max(c0,b)-max(m0,b)
    # is monotone in b, so the two endpoints suffice and use the same b.
    def gap(i,t):
        return np.maximum(best_c[:,i],b[:,t])-np.maximum(best_m[:,2-i],b[:,t])
    shared=np.column_stack((np.minimum(gap(0,0),gap(0,2)),uc[:,1]-um[:,1],
                            np.maximum(gap(2,0),gap(2,2))))
    tests=np.stack((difference(c,um),difference(m,uc),shared,difference(o,um),difference(o,uc)),axis=1)
    assert np.all(tests[...,0]<=tests[...,1]) and np.all(tests[...,1]<=tests[...,2])
    assert np.all(tests[:,0,1]<=shared[:,1]+1.e-12) and np.all(tests[:,1,1]<=-shared[:,1]+1.e-12)
    means=np.column_stack([s[:,1] for s in (b,c,m,o,uc,um,best_c,best_m)])
    return tests,means


def panel(src,field,extended=False):
    rows=src['examples']
    assert extended==(src['name'] in ('skytrain3','skytrain7'))
    all_scores=np.asarray([r[field] for r in rows])
    ties='any_tie' if extended else 'tie'
    bad=np.logical_or([r[ties] for r in rows],[r['cap'] for r in rows])
    d=np.asarray([r['slot'] for r in rows])
    stats={}
    tested=[]
    labels=[]
    for level in LEVELS:
        previous=None
        for menu in ((3,9) if extended else (3,)):
            prefix=src['name']+'.'+level+'.'+str(menu)
            order,index=indexes(src['columns'],level,menu==9)
            arr,sums=bounds(all_scores[:,order],bad[:,order],d,index)
            if previous is not None:
                assert np.array_equal(previous[:,:4],sums[:,:4])
                assert np.all(previous[:,4:]<=sums[:,4:])
            previous=sums
            tests=assignment.reduce_groups(arr,rows,src['groups'])
            results=assignment.reduce_groups(sums,rows,src['groups']).mean(axis=0)
            tested.append(tests)
            stats[prefix]=dict(zip(MEANS,results.tolist(),strict=True))
            labels.extend(prefix+'.'+name for name in TERMS)
    return labels,np.concatenate(tested,axis=1),stats


def sources(extended):
    if extended is None:
        for domain,models in assignment.inputs():
            yield tuple(models.values())
    else:
        assert extended in (3,7)
        picks=choices.decide()['rktrain3'][0]
        src=strength.read(strength.DATA/('skytrain'+str(extended)+'.json.gz'))
        assert src['name']=='skytrain'+str(extended)
        choices.compare(picks,src['examples'])
        yield (src,)


def family(field='score',extended=None):
    names=[]
    actual=[]
    distributions=[]
    means={}
    seeds=(np.random.SeedSequence(SEED).spawn(4) if extended is None else [SEED+1])
    for records,rng in zip(sources(extended),seeds,strict=True):
        paired=[]
        for item in records:
            cols,mat,details=panel(item,field,extended is not None)
            names.extend(cols)
            means.update(details)
            paired.append(mat)
        matrix=np.concatenate(paired,axis=1)
        actual.append(matrix.mean(axis=0))
        distributions.append(resample(matrix[:,:,1],np.random.default_rng(rng)))
    vals=np.vstack(actual)
    out=intervals(vals[:,1],np.hstack(distributions),names)
    assert len(names)==(120 if extended is None else 30)
    for name,(lo,estimate,hi) in zip(names,vals,strict=True):
        score=out['scores'][name]
        assert lo<=score['est']==estimate<=hi
        score['flag_min']=float(lo)
        score['flag_max']=float(hi)
    tests={}
    for key in means:
        run,lev,size=key.split('.')
        if lev!='n4':continue
        def supported(stage,term):
            return out['scores'][run+'.'+stage+'.'+size+'.'+term].get('sim_lo',0)>0
        high=supported('n4','M-UC')
        low=supported('f1','C-UM')
        native=supported('n1','C-UM')
        tests[run+'.'+size]=dict(fixed_low=low,native_low=native,high=high,
                                 both_fixed=low and high,both_native=native and high)
    return dict(seed=SEED+int(extended is not None),metric=field,extended=extended,means=means,
                joint=out,tests=tests)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--extended',choices=(3,7),type=int)
    p.add_argument('--exact',action='store_true')
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    result=family('exact' if a.exact else 'score',a.extended)
    if a.full:
        print(json.dumps(result,allow_nan=False))
        return
    for name,flags in result['tests'].items():print(name,flags)
    for name,v in result['joint']['scores'].items():
        print(name,*[round(100*v[k],3) if k in v else None for k in ('est','sim_lo','sim_hi','flag_min','flag_max')])


if __name__=='__main__':
    main()
