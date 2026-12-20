"""Decompose reader changes into a direction-free term and a term due to using the preview."""
import argparse
import json
import numpy as np
from . import choices, rates, receipt_rates, rate_limits
from .panels import intervals,resample
from .matched_effects import signature

SEED=270101
# Domain, run stem, preview identified before loading reader grades
PANELS=(('photo','kheval','pheval3'),('cord','kceval','pceval3'),
        ('mp','kdeval','pages'),('additional','rktrain','rktrain3'))
OUTPUTS=('D','random_D','VM','VC','VM-VC','G','random_G')
ENDPOINTS=('f1','n1','n4','n4-f1','n4-n1')
SCHEDULES={'fixed':('f1','f2','f3','n4'),'native':('n1','n2','n3','n4')}


def read_panel(stem,reader):
    key=stem+reader
    if stem=='rktrain':
        return receipt_rates.read(receipt_rates.DATA/(key+'.json.gz'))
    f=key+'.json.gz'
    data=rate_limits.read(rates.DATA.parent/'limits'/f)
    base=rates.read(rates.DATA/f)
    assert data['groups']==base['groups'] and data['dataset']==base['dataset']
    for x,y in zip(data['examples'],base['examples'],strict=True):
        assert all(x[k]==y[k] for k in ('group','annotated','slot','score','exact'))
    return data


def inputs():
    # Keep grade access outside the procedure that constructs the assignment.
    frozen=choices.decide()
    for domain,stem,selector in PANELS:
        z={}
        obs=None
        for m in '37':
            src=read_panel(stem,m)
            assert src['name']==stem+m and src['dataset']==('cord' if domain=='additional' else domain)
            q=signature(src)
            if obs is not None:assert q==obs
            obs=q
            choices.compare(frozen[selector][0],src['examples'])
            z[m]=src
        yield domain,z


def measure(grades,slot):
    # grades is [...,7] indexed B,M0,M1,C0,C1,O0,O1
    v=np.asarray(grades,dtype=float)
    directions=np.asarray(slot)
    assert v.shape[-1]==7 and np.all(np.isfinite(v)) and np.all((v>=0)&(v<=1))
    assert np.all((directions==0)|(directions==1))
    balanced=v[...,0]
    pair=v[...,1:].reshape((*v.shape[:-1],3,2))
    a=np.where(np.expand_dims(directions,axis=-1)==0,pair[...,0],pair[...,1])
    assert pair.shape[:-1]==a.shape
    neutral=pair.mean(axis=-1)
    gain=a-neutral
    value=gain[...,0]-gain[...,1]
    d=a[...,0]-a[...,1]
    random_d=neutral[...,0]-neutral[...,1]
    g=a[...,2]-balanced
    random_g=neutral[...,2]-balanced
    assert np.max(np.abs(d-random_d-value))<1.e-12
    assert np.max(np.abs(g-random_g-gain[...,2]))<1.e-12
    return np.stack((d,random_d,gain[...,0],gain[...,1],value,g,random_g),axis=-1)


def reduce_groups(mat,rows,n):
    group=np.asarray([r['group'] for r in rows])
    assert group.shape==(len(mat),) and set(group.tolist())==set(range(n))
    return np.stack([mat[group==j].mean(axis=0) for j in range(n)])


def stats(src,field):
    rows=src['examples']
    assert src['columns']==['B','M0','M1','C0','C1','O0','O1']
    assert tuple(src['rates'])==rates.RATES
    v=np.asarray([r[field] for r in rows],dtype=float).reshape(len(rows),len(rates.RATES),7)
    direction=np.asarray([r['slot'] for r in rows])[:,None]
    grades=measure(v,direction)
    assert grades.shape==(len(rows),7,7)
    by_group=reduce_groups(grades,rows,src['groups'])
    means=by_group.mean(axis=0)
    levels={t:by_group[:,i] for i,t in enumerate(rates.RATES)}
    for k in ('f1','n1'):
        levels['n4-'+k]=levels['n4']-levels[k]
    counts=dict(groups=src['groups'],requests=len(rows),
                mistakes=sum(r['slot']!=r['annotated'] for r in rows))
    desc={}
    for total,tags in SCHEDULES.items():
        seq={}
        for item in ('D','random_D'):
            points=[float(means[rates.RATES.index(t),OUTPUTS.index(item)]) for t in tags]
            seq[item]=dict(values=points,increases=sum(v>u+1.e-12 for u,v in zip(points,points[1:])))
        desc[total]=seq
    keys=[t+'.'+z for t in ENDPOINTS for z in OUTPUTS]
    return dict(**counts,curves=desc),dict(zip(keys,np.hstack([levels[t] for t in ENDPOINTS]).T,strict=True))


def joint(field='score'):
    chunks=[]
    points=[]
    columns=[]
    overview={}
    for (domain,data),seed in zip(inputs(),np.random.SeedSequence(SEED).spawn(len(PANELS)),strict=True):
        joined=[]
        for m,reader in data.items():
            name=reader['name']
            info,table=stats(reader,field)
            overview[name]=info
            for key,vec in table.items():
                points.append(float(vec.mean()))
                columns.append(name+'.'+key)
                joined.append(vec)
        chunks.append(resample(np.column_stack(joined),np.random.default_rng(seed)))
    assert len(columns)==280
    out=intervals(np.array(points),np.column_stack(chunks),columns)
    for key,info in overview.items():
        for total,lo in [('fixed','f1'),('native','n1')]:
            def val(t,z):
                return out['scores'][key+'.'+t+'.'+z]
            def positive(t,z):
                return val(t,z).get('sim_lo',0)>0
            def negative(t,z):
                return val(t,z).get('sim_hi',0)<0
            diff='n4-'+lo
            record=info['curves'][total]
            for z in ('D','random_D'):
                record[z].update(up=positive(diff,z),reversal=negative(lo,z) and
                                 positive('n4',z) and positive(diff,z))
            for t in (lo,'n4',diff):
                assert abs(val(t,'D')['est']-val(t,'random_D')['est']-val(t,'VM-VC')['est'])<1.e-12
            record['positive_for_all_mixtures']=all(record[k]['up'] for k in ('D','random_D'))
            record['switch_for_all_mixtures']=all(record[k]['reversal'] for k in ('D','random_D'))
    return dict(field=field,seed=SEED,summary=overview,family=out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exact',action='store_true')
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    v=joint('exact' if args.exact else 'score')
    if args.full:
        print(json.dumps(v,allow_nan=False))
        return
    print('Reader  Total  High minus low in points. Each entry is estimate [simultaneous interval].')
    for key,item in v['summary'].items():
        for total,diff in [('fixed','n4-f1'),('native','n4-n1')]:
            columns=[]
            for term in ('D','random_D','VM-VC'):
                y=v['family']['scores'][key+'.'+diff+'.'+term]
                c=[f"{y[k]*100:.2f}" if k in y else 'NA' for k in ('est','sim_lo','sim_hi')]
                columns.append(f"{term} {c[0]} [{c[1]}, {c[2]}]")
            print(key,total,*columns)


if __name__=='__main__':
    main()
