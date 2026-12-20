"""Increase retained counts separately for the predicted and other image. The coefficient sum is fixed."""
import argparse
from collections import defaultdict
import gzip
import json
from statistics import fmean
from .rates import DATA as PARENT,DOMAINS,SIZES

DATA=PARENT.parent/'sides'
LEVELS=('LL','HL','LH','HH')
MASS=('even','target')
TERMS=('both','selected_low','other_low','selected_high','other_high','interaction','selected_mean','other_mean')
CONTRASTS=tuple(a+'.'+t for a in MASS for t in TERMS)+('change.both','change.selected','change.other')

def read(path):
    src=json.loads(gzip.decompress(path.read_bytes()))
    assert path.name==src['name']+'.json.gz'
    assert src['levels']==list(LEVELS) and src['mass']==list(MASS)
    expected=SIZES[DOMAINS.index(src['dataset'])]
    assert (src['groups'],len(src['examples']))==((1,1 if src['dataset']=='mp' else 8) if src['smoke'] else expected)
    assert set(r['group'] for r in src['examples'])==set(range(src['groups']))
    for row in src['examples']:
        assert row['slot'] in (0,1) and row['annotated'] in (0,1)
        for k in ('score','exact','cap','tie'):
            assert len(row[k])==16 and all(0<=x<=1 for x in row[k])
        assert set(row['cap']+row['tie']+row['exact'])<={0,1}
        for k in ('old','old_exact','different'):
            assert len(row[k])==8 and all(0<=x<=1 for x in row[k])
    return src

def compare(z):
    ll,hl,lh,hh=z
    result=dict(both=hh-ll,selected_low=hl-ll,other_low=lh-ll,selected_high=hh-lh,other_high=hh-hl,
                interaction=hh-hl-lh+ll,selected_mean=(hl-ll+hh-lh)/2,other_mean=(lh-ll+hh-hl)/2)
    assert abs(result['selected_mean']+result['other_mean']-result['both'])<1e-12
    return result

def row_effects(row,field='score',orientation='slot'):
    d=row[orientation]
    vals=row[field]
    out={}
    for j,name in enumerate(MASS):
        y=vals[2*d+j::4]
        results=compare(y)
        for k,v in zip(LEVELS,y,strict=True):
            out[name+'.'+k]=v
        for k,v in results.items():out[name+'.'+k]=v
        old=row['old' if field=='score' else 'old_exact']
        for i,(k,u) in enumerate([('LL',y[0]),('HH',y[-1])]):
            t=i*4+2*d+j
            out[name+'.old_'+k]=old[t]
            out[name+'.drift_'+k]=u-old[t]
            out[name+'.changed_'+k]=row['different'][t]
    for u in ('both','selected','other'):
        k=u+('_mean' if u!='both' else '')
        out['change.'+u]=out['target.'+k]-out['even.'+k]
    assert abs(out['change.both']-out['change.selected']-out['change.other'])<1e-12
    return out

def grouped(item,field='score',orientation='slot',subset='all'):
    groups=defaultdict(list)
    for x in item['examples']:
        hit=x['slot']==x['annotated']
        if subset not in ('all','hit' if hit else 'miss'):continue
        groups[x['group']].append(row_effects(x,field,orientation))
    if not groups:return {},0
    cols={k:[fmean(x[k] for x in groups[g]) for g in sorted(groups)] for k in next(iter(groups.values()))[0]}
    return cols,sum(map(len,groups.values()))

def point(item,field='score',orientation='slot',subset='all'):
    cols,n=grouped(item,field,orientation,subset)
    return dict(questions=n,groups=len(cols.get('even.both',[])),scores={k:fmean(col) for k,col in cols.items()})

def joint(model=3,field='score',orientation='slot'):
    import numpy as np
    from .panels import intervals,resample
    from .inference import signs,holm
    names=[];estimates=[];samples=[];paired={}
    for d,domain,seed in zip('hcd',DOMAINS,np.random.SeedSequence(261216).spawn(3),strict=True):
        src=read(DATA/f'sd{d}eval{model}.json.gz')
        assert domain==src['dataset']
        values,n=grouped(src,field,orientation)
        assert n==len(src['examples'])
        mat=np.column_stack([values[k] for k in CONTRASTS])
        names0=[domain+'.'+k for k in CONTRASTS]
        estimates.extend(mat.mean(0))
        names.extend(names0)
        samples.append(resample(mat,np.random.default_rng(seed)))
        paired.update(signs(mat,names0,exact=domain!='mp'))
    assert len(names)==57
    result=intervals(np.asarray(estimates),np.hstack(samples),names)
    for metric in ('sign','flip'):
        corrected=holm({k:v[metric] for k,v in paired.items()})
        for k,v in corrected.items():paired[k][metric+'_holm']=v
    result['paired']=paired
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exact',action='store_true')
    p.add_argument('--annotated',action='store_true')
    p.add_argument('--model',choices=(3,7),type=int,default=3)
    p.add_argument('--joint',action='store_true')
    p.add_argument('--subset',choices=('hit','miss','all'),default='all')
    a=p.parse_args()
    params=('exact' if a.exact else 'score','annotated' if a.annotated else 'slot')
    if a.joint and a.subset!='all':p.error('the joint test requires the complete sample')
    print('Estimates in points')
    for path in sorted(DATA.glob(f'sd?eval{a.model}.json.gz')):
        item=read(path)
        result=point(item,*params,a.subset)
        print(item['name'],result['groups'],result['questions'])
        for mode in MASS:
            if not result['questions']:continue
            for term in LEVELS+('both','selected_mean','other_mean'):
                k=mode+'.'+term
                print(k,round(100*result['scores'][k],3))
    if a.joint:
        output=joint(a.model,*params)
        print('Joint intervals and Holm-adjusted sign flips')
        for name,x in output['scores'].items():
            print(name,*(round(100*x[k],3) if k in x else None for k in ('est','sim_lo','sim_hi')),
                  output['paired'][name]['flip_holm'])

if __name__=='__main__':main()
