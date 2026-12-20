"""Single joint family across the isolated page sessions and repeated original questions."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from . import bank_policy as p,bank_inputs as data,arrival_stats as primary,arrival_intervals as ci
from .orientation import near

SEED=261321
N=10000


def samples():
    rng=np.random.Generator(np.random.PCG64(SEED))
    rows={}
    for panel,n in (('window',119),('double',173)):
        index=rng.integers(0,n,size=(N,n))
        counts=np.stack([np.bincount(v,minlength=n) for v in index])
        assert counts.shape==(N,n) and np.all(counts.sum(1)==n)
        rows[panel]=counts
    return rows


def summarize(panel,galleries,rows,session):
    weight,design=primary.cohort(panel,galleries)
    n=design['groups']
    m=len(p.TERMS[panel])
    width=len(primary.METRICS)
    totals=np.zeros((n,m,width,5))
    tie=np.zeros((n,m,width,2))
    levels={}
    costs={}
    by_order={}
    mass=np.zeros(n)
    assert len(rows)==len(galleries)
    for j,(g,display) in enumerate(zip(galleries,rows,strict=True)):
        size=len(g['questions'])
        assert size==len(display)
        if size==1:continue
        u,s=g['group'],g['mass']
        t,options,val,price=p.view(panel,g,display,session[j] if panel=='window' else None)
        assert t.shape==(m,width,5)
        totals[u]+=s*t
        tie[u]+=s*options
        mass[u]+=s
        for k,v in val.items():levels[k]=levels.get(k,0)+s*v
        for k,v in price.items():
            z=costs.setdefault(k,{a:0. for a in v})
            for field,x in v.items():z[field]+=s*float(x)
        if panel=='window':
            a=by_order.setdefault(str(g['display']),{})
            for k,v in val.items():a[k]=a.get(k,0)+v/n
    near(mass,weight)
    assert not totals[weight==0].any() and not tie[weight==0].any()
    assert np.min(totals[:,:,:,0]-tie[:,:,:,0])>=-1.e-12
    assert np.min(tie[:,:,:,1]-totals[:,:,:,0])>=-1.e-12
    den=weight.sum()
    levels={k:v/den for k,v in levels.items()}
    for a in costs.values():
        for k in a:a[k]=float(a[k]/den)
    near(p.contrasts(panel,levels),totals[:,:,:,0].sum(0)/den)
    near(levels['Ub'],(levels['A']+levels['O'])/2)
    near(levels['A']-levels['D'],levels['split_vs_long_gain']+levels['split_vs_long_loss'])
    near(levels['A']-levels['F'],levels['split_vs_full_gain']+levels['split_vs_full_loss'])
    if panel=='window':
        for k,v in levels.items():near(v,(by_order['0'][k]+by_order['1'][k])/2)
        for label in ('H','M'):
            left=levels['A']-levels[label+'c']
            bridge=[levels['A']-levels['D'],levels['D']-levels['L'+label],
                    levels['L'+label]-levels[label+'c']]
            near(left,sum(bridge))
    return dict(totals=totals,weight=weight,design=design,cost=costs,tied=tie,levels=levels,order=by_order)


def joint(point,sim):
    assert point.shape==(18,) and sim.shape==(N,18)
    assert np.isfinite(point).all() and np.isfinite(sim).all()
    se=sim.std(axis=0,ddof=1)
    idx=se>1.e-12
    critical=None
    if idx.any():
        standardized=(sim[:,idx]-point[idx])/se[idx]
        values=np.max(abs(standardized),axis=1)
        critical=float(np.quantile(values,.95,method='inverted_cdf'))
        assert critical==float(np.partition(values,9499)[9499])
    scores={}
    for j,k in enumerate(p.NAMES):
        z=scores[k]=dict(est=float(point[j]),se=float(se[j]),direction='unresolved')
        if idx[j]:
            lo=point[j]-critical*se[j]
            hi=point[j]+critical*se[j]
            z.update(sim_lo=float(lo),sim_hi=float(hi))
            if lo>0:z['direction']='positive'
            if hi<0:z['direction']='negative'
    return dict(critical=critical,scores=scores,seed=SEED,draws=N,varied=int(idx.sum()),planned=18,
                method='inverted_cdf',simultaneous=list(p.NAMES))


def decisions(metrics):
    def positive(panel,*keys):
        return all(metrics[panel+'.'+k]['direction']=='positive' for k in keys)
    return dict(signed=positive('window','Hb-Mb','A-Mb'),
                ahead_of_W_and_Sc=positive('window','A-W','A-Sc'),
                original_gain=positive('double','A-Ub'),
                original_majority=positive('double','A-Z','J'),
                ahead_of_original_W=positive('double','A-W'))


def inference(parts,draws,j):
    records={}
    centers=[]
    dists=[]
    for panel in data.PANELS:
        info=parts[panel]
        w=info['weight']
        counts=draws[panel]
        matrix=info['totals'][:,:,j,:]
        den=counts@w
        assert den.min()>0
        v=matrix.sum(0)/w.sum()
        opt=info['tied'][:,:,j,:].sum(0)/w.sum()
        centers.append(v[:,0])
        dists.append((counts@matrix[:,:,0])/den[:,None])
        names=p.TERMS[panel]
        x={k:float(val[j]) for k,val in info['levels'].items()}
        orientations={o:{k:float(f[j]) for k,f in z.items()} for o,z in info['order'].items()}
        records[panel]=dict(totals={k:matrix[:,i,0].tolist() for i,k in enumerate(names)},
                            mass=w.tolist(),levels=x,orientations=orientations,
                            diagnostic={k:dict(**ci.bounds(v[i]),selector_lo=float(opt[i,0]),
                                              selector_hi=float(opt[i,1])) for i,k in enumerate(names)})
        near(p.contrasts(panel,x),v[:,0])
    family=joint(np.concatenate(centers),np.concatenate(dists,axis=1))
    for panel,r in records.items():
        for k,h in r.pop('diagnostic').items():
            v=family['scores'][panel+'.'+k]
            near(v['est'],h['est'])
            v.update(h)
    return dict(family=family,groups=records,decisions=decisions(family['scores']))


def report(x,views,session,audit):
    pieces={k:summarize(k,views[k],x['rows'][k],session) for k in data.PANELS}
    draws=samples()
    panels={k:inference(pieces,draws,j) for j,k in enumerate(primary.METRICS)}
    return dict(primary='default.score',design={k:v['design'] for k,v in pieces.items()},audit=audit,
                cost={k:v['cost'] for k,v in pieces.items()},panels=panels)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=data.DATA)
    a=parser.parse_args()
    print(json.dumps(report(*data.read(a.data)),sort_keys=True,allow_nan=False))
