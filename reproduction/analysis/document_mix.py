"""Natural two-page ranking assignment. Treat every connected component as one sampling unit."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,gzip,json
import numpy as np
from . import execution,repeats,checked_preview as links

DATA=Path(__file__).resolve().parents[1]/'data'/'document_mix'
KEY='dmeval3'
DEV='dmsm3'
WIDTHS=(768,192)
TAGS=('SS','GG','SG','GS','O','Paid')
NAMES=tuple(f'{k}.{t}' for k in WIDTHS for t in TAGS)
OVERLAP={'768.SS':'B768','192.Paid':'B384','192.O':'S384'}
PREVIOUS=tuple(OVERLAP)
FIELDS=('score','exact','tie','cap')
DIFF=('score','exact','tie','cap','text','length','first_token','tokens','margin','trace')
POLICIES=('SG','GS','SS','GG','page1','page2','Paid','O')
FAMILY=tuple(f'{k}.SG-{t}' for k in WIDTHS for t in POLICIES[1:])+('change.SG-GS',)
SEED=261310
assert len(FAMILY)==15 and len(NAMES)==12


def validate(z):
    assert z['name']==KEY and z['groups']==173 and z['galleries']==184
    assert tuple(z['arms'])==NAMES and tuple(z['prior'])==PREVIOUS
    groups=defaultdict(set)
    slots=[]
    rows=z['rows']
    assert len(rows)==834
    for r in rows:
        for name in ('group','gallery','slot','target','choice_tie'):assert type(r[name]) is int
        assert r['slot'] in (0,1) and r['target'] in (0,1) and r['choice_tie'] in (0,1)
        if r['choice_tie']:assert r['slot']==0
        slots.append(r['group'])
        groups[r['gallery']].add(r['group'])
        assert all(len(r[f])==12 for f in FIELDS)
        for f in FIELDS[1:]:assert set(r[f])<={0,1}
        assert all(0<=x<=1 and x>=y for x,y in zip(r['score'],r['exact'],strict=True))
        for f in DIFF:
            val=r['changes'][f]
            assert len(val)==3 and set(val)<={0,1}
        for a,b in [('first_token','tokens'),('text','tokens'),('length','tokens'),
                    ('score','text'),('exact','text'),('cap','trace'),('margin','trace'),('tokens','trace')]:
            assert all(u<=v for u,v in zip(r['changes'][a],r['changes'][b],strict=True))
        ids=r['same_input'];trace=r['same_trace']
        assert len(ids)==len(trace)==12 and ids==[ids.index(x) for x in ids]
        assert trace==[trace.index(x) for x in trace]
        for i,(x,y) in enumerate(zip(ids,trace,strict=True)):
            assert ids[i]==ids[y]
            assert NAMES[i].split('.')[0]==NAMES[x].split('.')[0]
            for f in FIELDS:assert r[f][i]==r[f][y]
    assert slots==sorted(slots) and set(slots)==set(range(173))
    assert sorted(groups)==list(range(184)) and all(len(u)==1 for u in groups.values())
    assert sum(r['slot']!=r['target'] for r in rows)==154
    return z


def read(path):
    assert path.name==KEY+'.json.gz'
    return validate(json.loads(gzip.decompress(path.read_bytes())))


def reconcile(z,root):
    archive=links.check(root)
    assert archive['ordered']==z['sources']
    orig=execution.read(root/'execution/paeval3.json.gz')['rows']
    preview=links.read(root/'preview/pweval3.json.gz')['examples']
    repeated=links.read(root/'execution/repeats.json.gz')
    for r,y,p in zip(z['rows'],orig,preview,strict=True):
        assert r['group']==y['group']==p['group']
        assert (r['slot'],r['target'],r['choice_tie'])==(p['small'],p['annotated'],p['st'])
        for j,k in enumerate(PREVIOUS):
            for f in FIELDS:
                old=y['live'][f][execution.ARMS.index(OVERLAP[k])]
                new=r[f][NAMES.index(k)]
                assert int(new!=old)==r['changes'][f][j]
    assert repeated['signatures']==831 and len(repeated['duplicates'])==3
    for pair in repeated['duplicates']:
        a,b=[z['rows'][j] for j in pair['rows']]
        assert all(a[k]==b[k] for k in ('group','gallery','slot','choice_tie','same_input'))
    return orig,repeated


def locate(k,policy,slot):
    assert k in WIDTHS and slot in (0,1) and policy in POLICIES
    if policy in ('SG','GS'):tag=policy[::1-2*slot]
    else:tag={'page1':'SG','page2':'GS'}.get(policy,policy)
    return NAMES.index(f'{k}.{tag}')


def designs(slot):
    contrasts={}
    for k in WIDTHS:
        left=locate(k,'SG',slot)
        for policy in POLICIES[1:]:
            right=locate(k,policy,slot)
            contrasts[f'{k}.SG-{policy}']=[(left,1),(right,-1)]
    contrasts['change.SG-GS']=contrasts['768.SG-GS']+[(x,-c) for x,c in contrasts['192.SG-GS']]
    assert tuple(contrasts)==FAMILY
    return contrasts


def contribution(row,grade,terms):
    # Only cancel two terms when the complete input and recorded response match.
    unique=Counter()
    for i,c in terms:unique[row['same_trace'][i]]+=c
    point=low=high=0.
    for i,c in unique.items():
        x=c*row[grade][i]
        point+=x
        if row['cap'][i] or row['tie'][i]:
            low+=min(0,c);high+=max(0,c)
        else:
            low+=x;high+=x
    assert low<=point+1.e-12 and point<=high+1.e-12
    return point,low,high


def group_mean(a,cluster):
    assert len(a)==len(cluster) and cluster.ndim==1
    count=np.bincount(cluster)
    assert np.all(count>0)
    y=np.zeros((len(count),*a.shape[1:]))
    np.add.at(y,cluster,a)
    return y/count.reshape((len(count),)+(1,)*(a.ndim-1))


def gallery_check(rows,k,grade):
    group=np.asarray([r['group'] for r in rows])
    display=np.asarray([r['gallery'] for r in rows])
    h=np.asarray([1-r['slot'] for r in rows])
    left,right=[np.asarray([r[grade][locate(k,p,r['slot'])] for r in rows]) for p in ('page1','page2')]
    avg=group_mean(h,display)
    chance=avg[display]
    effect=(h-chance)*(left-right)
    actual=np.where(h,left,right)
    expected=chance*left+(1-chance)*right
    assert np.allclose(effect,actual-expected)
    value=lambda v:float(group_mean(v,group).mean())
    return dict(active=int(((avg!=0)&(avg!=1)).sum()),galleries=len(avg),slot_one=int(h.sum()),
                actual=value(actual),expected=value(expected),change=value(effect))


def replay(z,prior):
    out={}
    for j,key in enumerate(PREVIOUS):
        i=NAMES.index(key)
        col=execution.ARMS.index(OVERLAP[key])
        totals={k:sum(r['changes'][k][j] for r in z['rows']) for k in DIFF}
        for f in ('score','exact'):
            diff=[r[f][i]-q['live'][f][col] for r,q in zip(z['rows'],prior,strict=True)]
            totals[f+'_positive']=sum(v>0 for v in diff)
            totals[f+'_negative']=sum(v<0 for v in diff)
            assert totals[f]==totals[f+'_positive']+totals[f+'_negative']
        out[key]=totals
    return out


def assess(rows,meta,grade):
    assert len(rows)==834 and grade in ('score','exact')
    group=np.asarray([r['group'] for r in rows])
    valid=np.asarray([r['target']==r['slot'] for r in rows])
    choice=[designs(s) for s in (0,1)]
    values=np.asarray([[contribution(r,grade,q) for q in choice[r['slot']].values()] for r in rows])
    assert values.shape==(834,15,3) and np.allclose(values[:,0,0]-values[:,7,0],values[:,-1,0])
    samples=group_mean(values,group)
    assert samples.shape==(173,15,3)
    report=execution.comparison(samples[:,:,0],list(FAMILY),SEED)
    report.update(seed=SEED,groups=173,records=len(rows),totals={},gallery={},by_width={},
                  duplicate_checks={},descriptive=[])
    for k in WIDTHS:
        for p in POLICIES:
            v=np.asarray([r[grade][locate(k,p,r['slot'])] for r in rows])
            report['totals'][str(k)+'.'+p]=float(group_mean(v,group).mean())
        a=gallery_check(rows,k,grade)
        assert abs(a['actual']-report['totals'][f'{k}.SG'])<1.e-12
        report['gallery'][str(k)]=a
        # A true flag supports positive differences against all named alternatives.
        def supported(*others):return all(report['scores'][f'{k}.SG-{p}'].get('sim_lo',0)>0 for p in others)
        report['by_width'][str(k)]=dict(direction=supported('GS'),mixed=supported('GS','SS','GG'),
                               adaptive=supported('page1','page2'),paid=supported('Paid'),counts=supported('O'))
    hit=group_mean(values[:,:,0]*valid[:,None],group).mean(0)
    miss=group_mean(values[:,:,0]*(~valid)[:,None],group).mean(0)
    for j,key in enumerate(FAMILY):
        x,b,c=samples[:,j].mean(0).tolist()
        record=report['scores'][key]
        assert b<=x+1.e-12 and x<=c+1.e-12
        assert abs(x-record['est'])<1.e-12 and abs(x-hit[j]-miss[j])<1.e-12
        record.update(adverse=b,favorable=c,hit=float(hit[j]),miss=float(miss[j]),
                      higher=int((values[:,j,0]>1.e-12).sum()),lower=int((values[:,j,0]<-1.e-12).sum()))
        if 'sim_lo' not in record:report['descriptive'].append(key)
    for name,w in repeats.samples(meta,group.tolist()):
        a=repeats.estimates(values[:,:,0],group,w)
        r=a.pop('values')
        if name=='original':assert np.allclose(samples[:,:,0].mean(0),r)
        report['duplicate_checks'][name]=dict(**a,scores=dict(zip(FAMILY,r.tolist(),strict=True)))
    assert len(report['duplicate_checks'])==11
    return report


def summary(z,root):
    validate(z)
    orig,repeated=reconcile(z,root)
    rows=z['rows']
    mismatched=sum(len(set(r['same_trace']))-len(set(r['same_input'])) for r in rows)
    assert mismatched>=0
    return dict(name=KEY,questions=834,groups=173,galleries=184,
                calls=12*len(rows),matched=replay(z,orig),duplicates=z['duplicates'],
                repeated_masks=sum(12-len(set(r['same_input'])) for r in rows),
                collision_drift=mismatched,slot_one=sum(r['slot']==0 for r in rows),
                slot_two=sum(r['slot']==1 for r in rows),
                misses=sum(r['slot']!=r['target'] for r in rows),
                preview_ties=sum(r['choice_tie'] for r in rows),
                **{f:sum(sum(r[f]) for r in rows) for f in ('cap','tie')},
                **{g:assess(rows,repeated,g) for g in ('score','exact')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA.parent)
    root=parser.parse_args().data
    obj=read(root/DATA.name/(KEY+'.json.gz'))
    print(json.dumps(summary(obj,root),allow_nan=False,indent=2))
