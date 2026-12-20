"""Borrowed page decisions on two original long-document workloads. One fixed probability sample."""
from fractions import Fraction as F
from collections import Counter
from math import sqrt,log,ceil
from pathlib import Path
from hashlib import sha256
import json,argparse
import numpy as np
from . import document_reuse as doc,balanced_inputs as inputs
from rerun.programs import document_draw as design

PANELS=doc.PANELS
PRIMARY=doc.PRIMARY
AUX=('O-Z','C-O','C-F','O-F','J_first','Share-F','Share-Z')
AUX_LABELS=tuple(f'{p}.{nm}' for p in ('MP','External') for nm in AUX)
LEVELS=('C','O','Z','F','Share')
TERMS=LEVELS+('C-Z','J')+AUX
METRICS=('ANLS','exact','literal','exact_literal')
TAGS=('first_or_cap','tie_or_cap')
DRAW='answer-draw.json'
SHA='58ff9029f5d9f790e6f2c339d478d14408757ff3e93ab385743956c85749fb9d'
FILE='physical-answers.json.gz'
EXTERNAL=('omit_none','scalar','valid','drop_invalid','omit_mismatch','drop_issue','drop_anomaly','omit_all')


def read(root=doc.data.DATA):
    x=doc.read(root)
    b=(doc.data.DATA/DRAW).read_bytes()
    if (root/DRAW).exists():assert (root/DRAW).read_bytes()==b
    assert sha256(b).hexdigest()==SHA
    sample=json.loads(b)
    qa=doc.data.arrivals.known.pages.link.read(root/FILE)
    return x,qa,sample


def coefficients(row,n,m):
    """Each physical question and page is a single response, reused across all policies."""
    weights=design.weights(row,n,m)
    levels=[weights[k] for k in LEVELS]
    y=[]
    for c,o,z,f,s in zip(*levels,strict=True):
        y.append((c,o,z,f,s,c-z,2*o-c-z,o-z,c-o,c-f,o-f,2*o-c-f,s-f,s-z))
    assert len(y)==len(row['cols'])
    res=np.array(y,float)
    assert np.max(abs(res.sum(axis=0)-np.r_[np.ones(len(LEVELS)),np.zeros(len(TERMS)-len(LEVELS))]))<1e-12
    return res


def credits(answers):
    """Score once per record, then average all records with the same model input."""
    assert answers
    for call in answers:
        assert call
        for g in call:inputs.graded(g)
        assert all(g[2:]==call[0][2:] for g in call)
    y=[np.array(call,float)[:,:2] for call in answers]
    z=np.asarray([[a[:,0].mean(),(a[:,0]==1).mean(),a[:,1].mean(),(a[:,1]==1).mean()] for a in y])
    assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1
    return z


def perturb(coef,base,free):
    """Sharp endpoints for a fixed list of actions and an interval of [0,1] per free grade."""
    fixed=coef.T @ (base*(~free))
    loose=coef*free[:,None]
    low=fixed+np.minimum(0.,loose).sum(axis=0)
    high=fixed+np.maximum(0.,loose).sum(axis=0)
    center=coef.T @ base
    assert np.max(low-center)<1e-12 and np.max(center-high)<1e-12
    return np.stack([low,high])


def per_request(row,n,m,answers,picks,i,kind,weight,allowed):
    x=credits(answers)
    coef=coefficients(row,n,m)
    values=x.T@coef
    cell=np.array([a[0][2:] for a in answers],int)
    length,cap,first,tie,reserved,blank=cell.T
    first_mask=(cap+first)>0
    any_mask=(cap+tie)>0
    stability=np.stack([perturb(coef,x[:,0],f) for f in (first_mask,any_mask)])
    changes=F(n-picks.count(picks[i]),n-1)
    assert abs(float(changes)-(1-coef[row['cols'].index(picks[i]),1]))<1.e-12
    if not changes:assert np.max(abs(values[:,TERMS.index('C-O')]))<1e-12
    draw_o=F(row['borrow_mass'],n-1)
    draw_z=F(row['ref_mass'],m)
    physical=dict(calls=len(answers),records=sum(map(len,answers)),generated=int(length.sum()),
                  caps=int(cap.sum()),last=int(((length==32)&(cap==0)).sum()),
                  first=int(first.sum()),ties=int(tie.sum()),reserved=int(reserved.sum()),blank=int(blank.sum()),
                  ref_positive=int(draw_z>0),borrow_positive=int(draw_o>0),
                  first_or_cap=int(first_mask.sum()),tie_or_cap=int(any_mask.sum()))
    usage=np.column_stack([length,cap,first,tie,reserved,blank])
    return dict(value=values,weight=weight,stress=stability,changes=changes,kind=kind,
                costs=coef[:,:len(LEVELS)].T@usage,allowed=allowed,masses=(draw_o,draw_z),physical=physical)


def select(k,e,kind,i,obj):
    if k=='long':
        assert kind=='MP'
        return {'main','drop_repeated'} if e['unit'] not in obj['omit'] else {'main'}
    assert kind in {'Str','Int','Float','NoneType','List'}
    bad=doc.invalid(e,1)
    invalid=not doc.valid_key(e['targets'][i][0]-1,len(e['pixel']))
    tests=dict(omit_none=kind!='NoneType',scalar=kind in ('Str','Float','Int'),valid=not invalid,
               drop_invalid=not bad,omit_mismatch=e['file']!=98,drop_issue=not e['issue'],
               drop_anomaly=not e['anomaly'],omit_all=not (bad or e['file']==98 or e['issue'] or e['anomaly']))
    assert tuple(tests)==EXTERNAL
    return {'main'}|{name for name,q in tests.items() if q}


def panel(obj,table,sample,k):
    bank=[];combined=Counter();types=Counter()
    for e,q,perms in zip(obj[k],table[k],sample[k],strict=True):
        n=len(e['targets']);m=len(e['pixel'])
        assert e['file']==q['file'] and len(q['answers'])==len(q['formats'])==n
        assert set(q)=={'file','answers','formats','cells'}
        h=[doc.choice(x) for x in e['scores']]
        design_rows=design.assign(h,m,perms,table['mode'])
        assert [v['cols'] for v in design_rows]==q['cells']
        w=doc.weight(obj,k,e,False)
        cells=[]
        for i,(t,labels,ans,kind) in enumerate(zip(design_rows,e['targets'],q['answers'],q['formats'],strict=True)):
            assert len(ans)==len(t['cols']) and all(len(a)==len(labels) for a in ans)
            r=per_request(t,n,m,ans,h,i,kind,w,select(k,e,kind,i,obj))
            cells.append(r)
            combined.update(r['physical'])
            types[kind]+=1
        slots=set(j for t in design_rows for j in t['cols'])
        combined.update(pages=len(slots),queries=n,displays=1)
        bank.append(cells)
    assert types==({'MP':1918} if k=='long' else dict(Int=123,Float=92,Str=178,List=75,NoneType=7))
    assert combined['calls']<=sum(len(e['targets'])*len(e['pixel']) for e in obj[k])
    if table['mode']=='full':assert not combined['borrow_positive']
    return bank,dict(combined,formats=dict(types))


def summary(bank,variant):
    rows=[r for block in bank for r in block if variant in r['allowed']]
    values=[r['value'] for r in rows]
    mass=sum(r['weight'] for r in rows)
    weights=[r['weight']/mass for r in rows]
    assert sum(weights)==1
    w=np.asarray(weights,float)
    pooled=np.einsum('i,ijk->jk',w,np.asarray(values))
    change=sum(a*r['changes'] for a,r in zip(weights,rows,strict=True))
    scores={}
    for metric,s in zip(METRICS,pooled,strict=True):
        p={key:float(v) for key,v in zip(TERMS,s,strict=True)}
        assert abs(p['J']-(p['O-Z']-p['C-O']))<1e-11 and abs(p['C-O']-p['C']+p['O'])<1e-11
        p['loss_given_change']=p['C-O']/float(change) if change else None
        scores[metric]=p
    stats=dict(requests=len(rows),displays=sum(any(variant in r['allowed'] for r in b) for b in bank),
               mass=str(mass),change=float(change),scores=scores)
    if variant!='main':return stats
    ranges=np.einsum('i,ijkl->jkl',w,np.asarray([r['stress'] for r in rows]))
    stats['stability']={name:{nm:[float(lo),float(hi)] for nm,lo,hi in zip(TERMS,*a,strict=True)}
                        for name,a in zip(TAGS,ranges,strict=True)}
    cost=np.einsum('i,ijk->jk',w,np.asarray([r['costs'] for r in rows]))
    stats['outputs']={key:dict(zip(('steps','caps','first','ties','reserved','blank'),map(float,y),strict=True))
                      for key,y in zip(LEVELS,cost,strict=True)}
    z=[sum((a*r['masses'][j])**2 for a,r in zip(weights,rows,strict=True)) for j in range(2)]
    stats['sample']=bounds(z,scores['ANLS'])
    return stats


def bounds(squares,means):
    """Four simultaneous fixed-table two-sided inequalities for O and Z in two panels."""
    o,z=(sqrt(log(8/.05)*float(q)/2) for q in squares)
    radii={'O':o,'Z':z,'C-Z':z,'J':2*o+z,'O-Z':o+z,'C-O':o}
    return dict(squares=list(map(str,squares)),radius=radii,
                interval={k:[means[k]-v,means[k]+v] for k,v in radii.items()})


def protocol_cost(obj,k):
    """Visual appearances per answer. One first question is uniform among distinct requests."""
    mass=F(0)
    pl=F(0);short=F(0);text=F(0);saved=F(0)
    for e in obj[k]:
        n=len(e['length']);m=len(e['pixel'])
        wt=doc.weight(obj,k,e,False)
        unit=n*wt
        mass+=unit
        pl+=unit*192*m
        short+=wt*192*m
        text+=wt*m*(39*n+sum(e['length']))
        saved+=wt*m*F(39*n+sum(e['length']),n)
    return dict(reader=384,current=float(pl/mass),other=float(pl/mass),share=float(short/mass),
                selector_text=float(text/mass),share_text=float(saved/mass))


def draws(obj,bank,k,rng,wider):
    ids,groups=doc.units(obj,k,wider)
    if not wider:assert ids==(396 if k=='long' else 119)
    mat=np.zeros((ids,3+len(AUX)))
    idx=[TERMS.index(x) for x in ('C-Z','J')+AUX]
    for j,cells in zip(groups,bank,strict=True):
        for r in cells:
            w=float(r['weight'])
            mat[j,:-1]+=r['value'][0,idx]*w
            mat[j,-1]+=w
    if k=='external':mat[:,1]*=-1
    t=rng.integers(ids,size=(doc.SAMPLES,ids))
    out=np.vstack([mat[t[j:j+128]].sum(axis=1) for j in range(0,len(t),128)])
    assert (out[:,-1]>0).all() and np.isfinite(out).all()
    return dict(groups=ids,active=int(np.sum(mat[:,-1]>0)),samples=out[:,:-1]/out[:,[-1]],
                center=mat[:,:-1].sum(axis=0)/mat[:,-1].sum())


def joint(names,obs,reps):
    assert len(obs)==len(names)==reps.shape[1] and len(reps)==doc.SAMPLES
    sd=reps.std(axis=0,ddof=1)
    if not np.isfinite(sd).all() or sd.min()<=0 or (np.ptp(reps,axis=0)==0).any():
        return dict(valid=False,supported=False)
    q=np.max(abs((reps-obs)/sd),axis=1)
    critical=float(np.quantile(q,.95,method='inverted_cdf'))
    assert critical==sorted(q)[ceil(.95*len(q))-1]
    diff=sd*critical
    return dict(valid=True,supported=bool(np.all(obs>diff)),critical=critical,
                interval={name:dict(value=float(v),se=float(s),low=float(v-dv),high=float(v+dv))
                          for name,v,s,dv in zip(names,obs,sd,diff,strict=True)})


def family(obj,banks,points,wider=False):
    rng=np.random.Generator(np.random.PCG64(doc.SEED))
    a,b=[draws(obj,banks[k],k,rng,wider) for k in PANELS]
    for sign,s,k in zip((1,-1),(a,b),PANELS,strict=True):
        values=points[k]['main']['scores']['ANLS']
        assert np.max(abs(s['center']-[values['C-Z'],sign*values['J'],*[values[x] for x in AUX]]))<1e-11
    order=lambda x,y:np.stack([x[...,0],y[...,0],x[...,1],y[...,1]],axis=-1)
    extra=lambda x,y:np.concatenate([x[...,2:],y[...,2:]],axis=-1)
    c=a['center'],b['center']
    m=a['samples'],b['samples']
    primary=joint(PRIMARY,order(*c),order(*m))
    assert primary==doc.simultaneous(order(*c),order(*m))
    return dict(primary=primary,secondary=joint(AUX_LABELS,extra(*c),extra(*m)),
                seed=doc.SEED,replicates=doc.SAMPLES,groups=[a['groups'],b['groups']],active=[a['active'],b['active']])


def examine(obj,table,sample):
    doc.validate(obj)
    assert set(table)=={'physical','draw','mode',*PANELS}
    assert table['physical']==design.digest(obj) and table['mode'] in design.MODES
    sizes={k:[[len(e['targets']),len(e['pixel'])] for e in obj[k]] for k in PANELS}
    assert table['draw']==SHA==design.validate(sample,sizes)
    banks={};stats={};audit={};cost={}
    for k in PANELS:
        banks[k],audit[k]=panel(obj,table,sample,k)
        variants=('main','drop_repeated') if k=='long' else ('main',)+EXTERNAL
        stats[k]={v:summary(banks[k],v) for v in variants}
        cost[k]=protocol_cost(obj,k)
    assert stats['external']['scalar']['requests']==393 and stats['external']['valid']['requests']==470
    assert stats['external']['omit_none']['requests']==468
    assert sum(v['calls'] for v in audit.values())<=design.LIMITS[table['mode']]
    joint_ok=(stats['long']['main']['sample']['interval']['J'][0]>0 and
              stats['external']['main']['sample']['interval']['J'][1]<0 and
              all(stats[k]['main']['sample']['interval']['C-Z'][0]>0 for k in PANELS))
    return dict(mode=table['mode'],main=family(obj,banks,stats),wider=family(obj,banks,stats,True),
                sampling_conjunction=joint_ok,panels=stats,charge=cost,audit=audit)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=doc.data.DATA)
    a=p.parse_args()
    print(json.dumps(examine(*read(a.data)),indent=2,allow_nan=False))
