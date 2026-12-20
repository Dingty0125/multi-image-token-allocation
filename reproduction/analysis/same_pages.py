"""Paired orientation, other-question controls and finite common-action bounds."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import same_page_inputs as a,orientation as ori,panels
from .orientation import near,bracket,values

SEED=261274
MENUS=['page']+[f'{m}.{arm}' for m in a.MODELS for arm in a.ARMS]
ORDINARY=[MENUS.index(m+'.'+t) for m in a.MODELS for t in a.ARMS[:2]]
META=('ordinary','balanced','paid')
M=len(MENUS)
G=173
H=len(a.ROUTES)
K=len(ori.NAMES)
assert M==22 and H==2 and K==6


def table(rows,metric,literal):
    """Return grade boxes in physical order before any repeated inputs are merged."""
    assert metric in ('score','exact')
    heights=[]
    for r in rows:
        grades=[]
        for m in a.MODELS:
            src=r['readers'][m]
            q=np.array(src[metric],float)
            if literal:
                for i,s in src['literal']:q[i]=s if metric=='score' else int(s==1)
            o=values(q)
            mask=np.logical_or(src['cap'],src['tie'])
            o[mask,1:]=[0.,1.]
            grades.append(o)
        heights.append(grades)
    return bracket(np.array(heights))


def groups(rows,distinct):
    """One component may include several different ordered page pairs."""
    sets=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for i,r in enumerate(rows):
        unit=r['input'] if distinct else i
        sets[r['group']][r['gallery']][unit].append(i)
    assert sorted(sets)==list(range(G))
    size=0
    for g,batches in sets.items():
        den=sum(map(len,batches.values()))
        size+=den
        for page,items in batches.items():
            yield g,page,len(items)/den,list(items.values())
    assert size==(831 if distinct else 834)


def design(rows,items,bank):
    """A repeated input's grade is its mean over all its references."""
    n=len(items)
    labels=np.zeros(n,int)
    bits=[]
    boxes=[]
    first=[]
    for i,index in enumerate(items):
        group=[rows[k] for k in index]
        assert all(len({r[k] for r in group})==1 for k in ('small','large','gallery','input'))
        bits.append([1-group[0][r] for r in a.ROUTES])
        labels[i]=group[0]['target'] if len({r['target'] for r in group})==1 else 2
        first.append(np.mean([1-r['target'] for r in group]))
        boxes.append(bank[index].mean(0))
    p=values(np.array(first))[:,None,:]
    data=np.stack(boxes)
    assert data.shape==(n,3,17,3)
    nonpage=data[:,:,3:,:].reshape(n,M-1,2,3)
    x=np.concatenate([p,nonpage[:,:,0,:]],axis=1)
    y=np.concatenate([1-p,nonpage[:,:,1,:]],axis=1)
    paid=np.concatenate([values(np.zeros((n,1))),data[:,:,2,:].repeat(7,axis=1)],axis=1)
    ordinary=data[:,:,[0,3,4,5,6],:]
    return x,y,paid,np.asarray(bits),labels,ordinary,data[:,:,:3,0]


def features(rows,items,bank):
    x,y,paid,h,labels,ordinary,base=design(rows,items,bank)
    p=ori.gallery(x,y,paid,h,labels)
    assert np.max(np.abs(p['categories'][:,0,0]))<1.e-12
    shared_five=ordinary[:,:,:,0].mean(0).max(1)
    five=np.zeros((2,3,2,3))
    for k in (0,1):
        for j in (0,1):
            pick=1+2*j+(1-h[:,k])
            delta=ori.five(ordinary,pick)
            menu=ORDINARY[j::2]
            two=p['effects'][k,menu,3]
            near(delta[:,0],p['levels'][k,menu,2]-shared_five)
            assert np.all(delta<=two+1.e-12)
            five[k,:,j]=delta
    p.update(balanced=base.mean(0),five=five,shared_five=shared_five)
    return p,h


def aggregate(rows,metric,literal=False,distinct=True):
    bank=table(rows,metric,literal)
    totals={}
    mass=np.zeros(G)
    eligibility=np.zeros(G)
    seen=set()
    active=np.zeros((H,G),int)
    conditional=np.zeros((G,3),int)
    sizes=defaultdict(int)
    for g,j,weight,items in groups(rows,distinct):
        assert j not in seen
        seen.add(j)
        n=len(items)
        p,h=features(rows,items,bank)
        has_other=n>1
        mass[g]+=weight
        eligibility[g]+=weight*has_other
        active[:,g]+=np.ptp(h,axis=0)
        conditional[g]+=p['mass']>0
        p['vary']=np.ptp(h,axis=0)
        p['first']=h.mean(0)
        p['agreement']=np.array([rows[ix[0]]['small']==rows[ix[0]]['large'] for ix in items]).mean()
        p['eligible_levels']=p['levels']*has_other
        p['eligible_effects']=p['effects']*has_other
        for k,v in p.items():
            if k not in totals:totals[k]=np.zeros((G,)+np.shape(v))
            totals[k][g]+=weight*v
        sizes['units']+=n
        sizes['eligible']+=n*has_other
        sizes['eligible_galleries']+=int(has_other)
        sizes['singletons']+=int(not has_other)
    assert len(seen)==184
    near(mass,1.)
    near(totals['mass'].sum(axis=1),eligibility)
    assert 0.<eligibility.mean()<1.
    counts=dict(sizes,components=G,eligible_components=int((eligibility>0).sum()),galleries=len(seen),
                eligible_mass=float(eligibility.mean()),agreement=float(totals['agreement'].mean()),
                categories={},choices={})
    for k,r in enumerate(a.ROUTES):
        counts['choices'][r]=dict(vary_galleries=int(active[k].sum()),vary_components=int((active[k]>0).sum()),
            first_mass=float(totals['first'][:,k].mean()),vary_mass=float(totals['vary'][:,k].mean()))
    for j,key in enumerate(ori.PAIR_KINDS):
        counts['categories'][key]=dict(galleries=int(conditional[:,j].sum()),components=int((conditional[:,j]>0).sum()),
                             mass=float(totals['mass'][:,j].sum()/eligibility.sum()))
    assert counts['eligible_galleries']==166 and counts['singletons']==18
    near(totals['effects'][:,0,:,4],totals['effects'][:,1,:,4])
    near(totals['categories'].sum(axis=2),totals['effects'][:,:,:,2,0])
    return totals,eligibility,counts


def assemble(total):
    columns={}
    ratios=[]
    for j,menu in enumerate(MENUS):
        for r,name in enumerate(a.ROUTES):
            for k,label in enumerate(ori.NAMES):
                if j==0 and label=='paid':continue
                columns[menu+'.'+name+'.'+label]=total['effects'][:,r,j,k]
                ratios.append(label=='other')
        columns[menu+'.difference']=total['delta'][:,j]
        ratios.append(True)
    assert len(columns)==284 and sum(ratios)==66
    return list(columns),bracket(np.stack(list(columns.values()),axis=1)),np.array(ratios)


def inference(total,eligibility,bootstrap):
    names,z,ratio=assemble(total)
    mu=z.mean(0)
    mu[ratio]/=eligibility.mean()
    bracket(mu)
    if bootstrap:
        samples=np.random.default_rng(SEED).integers(G,size=(10000,G))
        freq=np.stack([np.bincount(e,minlength=G) for e in samples])
        assert np.all(freq.sum(1)==G)
        denom=freq@eligibility
        assert np.all(denom>0)
        dist=freq@z[:,:,0]
        dist[:,ratio]/=denom[:,None]
        dist[:,~ratio]/=G
        for k in MENUS:
            i,j=[names.index(k+'.'+t+'.capacity') for t in a.ROUTES]
            assert np.array_equal(dist[:,i],dist[:,j])
            u,v=[names.index(k+'.'+t+'.other') for t in a.ROUTES]
            near(dist[:,u]-dist[:,v],dist[:,names.index(k+'.difference')])
        res=panels.intervals(mu[:,0],dist,names)
        res.update(seed=SEED,eligible_mass_range=[float(denom.min()/G),float(denom.max()/G)])
    else:
        res=dict(scores={k:dict(est=float(v)) for k,v in zip(names,mu[:,0],strict=True)},draws=0)
    for i,key in enumerate(names):
        x,b,c=mu[i].tolist()
        res['scores'][key].update(adverse=b,favorable=c)
    return res


def summarize(total,eligibility,report):
    w=eligibility.mean()
    p={k:t.mean(0) for k,t in total.items()}
    b={m:dict(zip(META,row.tolist(),strict=True),best_shared_five=float(p['shared_five'][k]))
       for k,(m,row) in enumerate(zip(a.MODELS,p['balanced'],strict=True))}
    out={}
    for j,menu in enumerate(MENUS):
        for u,name in enumerate(a.ROUTES):
            prefix=menu+'.'+name
            level=dict(zip(ori.LEVELS,p['levels'][u,j].tolist(),strict=True))
            if j==0:level.pop('paid')
            breakdown={}
            for k,tag in enumerate(ori.PAIR_KINDS):
                v=float(p['categories'][u,k,j])
                num=float(p['mass'][k])
                breakdown[tag]=dict(contribution=v/w,conditional=v/num if num>0 else None)
            pred=float(p['eligible_levels'][u,j,2]/w)
            other=report['scores'][prefix+'.other']['est']
            near(sum(t['contribution'] for t in breakdown.values()),other)
            line=dict(levels=level,eligible=dict(predicted=pred,other=pred-other),partners=breakdown)
            for col in ('shared','capacity'):
                ix=ori.NAMES.index(col)
                v=float(p['eligible_effects'][u,j,ix,0])
                gap=report['scores'][prefix+'.'+col]['est']
                line[col]=dict(eligible=v,conditional=v/w,singleton=gap-v)
                if col=='capacity':near(v,gap)
            if j in ORDINARY:
                m,k=divmod(ORDINARY.index(j),2)
                x,lo,hi=p['five'][u,m,k].tolist()
                line['five']=dict(est=x,adverse=lo,favorable=hi)
                near(x,level['predicted']-b[a.MODELS[m]]['best_shared_five'])
            out[prefix]=line
    return dict(controls=b,menus=out)


def evaluate(src,metric,literal=False,distinct=True):
    p,w,counts=aggregate(src['rows'],metric,literal,distinct)
    res=inference(p,w,distinct)
    return dict(metric=metric,literal=literal,distinct=distinct,counts=counts,
                analysis=res,**summarize(p,w,res))


def report(root=a.DATA):
    source=a.read(root)
    default=source['counts']
    decisions={}
    panels_out={}
    for method in ('default','literal'):
        for metric in ('score','exact'):
            for distinct in (True,False):
                key=method+'.'+metric+('.distinct' if distinct else '.raw')
                y=evaluate(source,metric,method=='literal',distinct)
                assert decisions.setdefault(str(distinct),y['counts'])==y['counts']
                panels_out[key]=y
    return dict(cells=default,repeated=source['duplicate_changes'],panels=panels_out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=a.DATA)
    print(json.dumps(report(p.parse_args().data),indent=2,allow_nan=False))
