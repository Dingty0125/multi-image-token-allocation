"""Retain the failed original check and audit the amended holdout controls separately."""
from collections import Counter
from .encoding import compare,geo
from .mixed_dual_checks import replays,pair_flags
from mixed_controls import digest
from ri_controls import PARTIAL,LABEL,POINTS,REFS,preflight,validate,form
from ri_design import R_KEYS,menu


def partial(answer):
    """Project a completed amended record into every field saved at the default failure."""
    lo,hi=answer['levels']
    assert lo['k']==96 and hi['k']==384
    lower=dict(k=96,direct=lo['direct'],split={
        k:lo['split'][k] for k in ('kv','outputs','check','anchors','combined')})
    incomplete=dict(k=384,direct=hi['direct'],split={})
    current=dict(answer,levels=[lower,incomplete])
    step=hi['split'];three=step['anchors'];native=three['direct']
    observed=step['replayed']['history']['native']
    reverse(native,observed)
    rev=observed['reverse']
    triple=observed['top']
    anchors=[step['outputs'][j]['tokens'][0] for j in (0,3,6)]
    combined=[hi['direct']['answers'][j]['tokens'][0] for j in (8,11,12)]
    return dict(block=0,completed=[],current={},direct=native,display=0,earlier=[],
                exception='AssertionError',form='A',gate='combined_cos',inspection=incomplete,
                k=384,left=anchors,max_gap=observed['gaps'],partial=current,prompt=0,reader='7b',
                reversed=rev,right=combined,rows=3,split=dict(answers=step['outputs'],check=step['check']),
                split_max_gap=['0.0']*7,tag='RR',top=triple,back=three['reverse'],
                cos=[str(v) for v in step['combined']['cos']])


def start(s,pack,stats):
    assert digest(partial(pack['galleries'][0]['answers'][0]['A']))==PARTIAL
    refs=preflight(s,pack['diagnostic'])
    names=(*REFS[1:],'three_default_math','combined_default_math')
    stats.update(three_math=Counter(),combined_math=Counter(),low=[],matched=0,
                 effects={k:Counter() for k in names},differences=[])
    return refs


def track(stats,name,loc,u,v,grade):
    flags=pair_flags(u,v,grade)
    row=stats['effects'][name]
    row.update(flags)
    a=grade(u['pred']);b=grade(v['pred'])
    for k,p in (('grade',1),('exact',2)):
        row[k+'_gain']+=int(b[p]>a[p])
        row[k+'_loss']+=int(b[p]<a[p])
    for key,t in [('cap','capped'),('length','generated')]:
        row[key+'_gain']+=int(v[t]>u[t])
        row[key+'_loss']+=int(v[t]<u[t])
    row['tie_gain']+=int(flags['tie_a']<flags['tie_b'])
    row['tie_loss']+=int(flags['tie_a']>flags['tie_b'])
    if u!=v:
        def view(z,g):
            return dict(first=z['tokens'][0],size=z['generated'],cap=z['capped'],
                        tie=0 in z['gaps'],amount=g[0],score=g[1],exact=g[2])
        stats['differences'].append(dict(check=name,row=loc,left=view(u,a),right=view(v,b),flags=flags))


def reverse(forward,observed):
    rev=observed['reverse']
    assert rev['check']==forward['check'] and rev['answers']==forward['answers'][::-1]
    assert observed['top']==[u['tokens'][0] for u in forward['answers']]
    assert observed['gaps']==['0.0']*len(forward['answers'])


def direct_trace(item,n,first,extra):
    raw=dict(item)
    history=raw.pop('history')
    replays(raw,n)
    assert set(history)=={'native','math','replay'}
    assert history['replay']['forward']==first
    for name,u in [('native',first),('math',extra),('replay',first)]:
        reverse(u,history[name])
    assert history['native']['reverse']==history['replay']['reverse']


def verify(s,q,length,stats,loc,grade,reference):
    k=q['k'];step=q['split'];point=loc+[k]
    assert s['development_control']==LABEL and s['smoke'] and s['model']=='7b'
    assert tuple(point)==POINTS[stats['matched']]
    validate(step['evidence'],reference,point)
    stats['matched']+=1
    n=len(menu(k))
    assert n==reference['rows']
    signs=step['evidence']
    direct_trace(q['replayed'],n,q['direct'],q['math'])
    direct_trace(step['replayed'],3,step['anchors']['direct'],step['three_math']['direct'])
    assert step['replayed']['before']==signs['hashes']['triple']
    assert step['replayed']['math']==signs['hashes']['three_math']
    seq=length-768+k
    geo.direct(q['math'],n,seq,s['eos'])
    geo.direct(step['three_math']['direct'],3,seq,s['eos'])
    # The original three-row path, its reversal, split hooks and packed lengths
    # are separately required by validate_level on the native payload.
    assert set(step['anchors'])=={'cos','top','direct','reverse'}
    assert set(step['three_math'])=={'cos','top','direct'}
    assert set(step['combined'])==set(step['combined_math'])=={'cos','top'}
    a,b=q['direct']['answers'],q['math']['answers']
    l,r=step['anchors']['direct']['answers'],step['three_math']['direct']['answers']
    for i,(u,v) in enumerate(zip(a,b,strict=True)):track(stats,'combined_default_math',point+[i],u,v,grade)
    for i,(u,v) in enumerate(zip(l,r,strict=True)):track(stats,'three_default_math',point+[i],u,v,grade)
    indices=[menu(k).index(t) for t in R_KEYS]
    assert indices==[8,11,12]
    native=[step['outputs'][i] for i in (0,3,6)]
    series=dict(split=native,triple=l,three_math=r,combined=[a[i] for i in indices],combined_math=[b[i] for i in indices])
    for key,values in signs['tests'].items():
        left,right=key.split('-')
        for t,u,v in zip(values,series[left],series[right],strict=True):
            assert t['first']==[u['tokens'][0],v['tokens'][0]]
    for name in REFS[1:]:
        check=step['anchors' if name=='triple' else name]
        assert form(signs,name)=={x:check[x] for x in ('cos','top')}
        for j,(left,right,c,t) in enumerate(zip(native,series[name],check['cos'],check['top'],strict=True)):
            assert type(t) is bool
            if c<=.99:
                assert name=='combined' and point+[j]==[0,0,384,2] and t
                stats['low'].append(dict(path=name,row=point+[j],cos=c))
            compare(stats,name,left,right,t,c,point+[3*j],grade)
            delta=dict(sequence=left['tokens']!=right['tokens'],trace=left!=right,
                       cap=left['capped']!=right['capped'],tie=(0 in left['gaps'])!=(0 in right['gaps']))
            stats[name].update({key:int(x) for key,x in delta.items()})
            if any(delta.values()):
                stats['traces'].append(dict(check=name,row=point+[3*j],changed=[k for k,b in delta.items() if b]))
            track(stats,name,point+[j],left,right,grade)


def decision(stats):
    if not __debug__:raise RuntimeError('enable assertions')
    assert stats['matched']==16 and stats['low']==[dict(path='combined',row=[0,0,384,2],cos=.9828317761421204)]
    assert stats['official']=={'A':8,'W':8} and stats['misses']==0
    assert stats['drift']['repeat']['rows']==96 and stats['drift']['repeat']['trace']==0
    assert stats['fp64']['max.score']<.001 and stats['fp64']['assignments']==0
    assert all(v==0 for k,v in stats['fp64'].items() if k.startswith('replaced.'))
    for name,count in zip(REFS[1:],[1,0,1,1],strict=True):
        r=stats[name]
        assert r['comparisons']==48 and r['first']==count
        assert (r['min_cosine']>.99)==(name!='combined')
    for name,row in stats['effects'].items():
        assert row['pairs']==(240 if name=='combined_default_math' else 48)
        for k in ('grade','exact'):assert row[k]==row[k+'_gain']+row[k+'_loss']
    stats.update(registered_default_pass=False,matched_control_pass=True,control=LABEL)
    return False


def require_both(work):
    from .ri import generate
    for m in ('3','7'):
        _,z=generate(work,'rism'+m)
        assert not z['misses'] and z['official']==dict(A=8,W=8)
        assert z['drift']['repeat']['trace']==0 and z['drift']['repeat']['rows']==96
        assert z['fp64']['max.score']<.001 and not z['fp64']['assignments']
        assert all(not v for k,v in z['fp64'].items() if k.startswith('replaced.'))
        if m=='3':
            assert z['sanity'] and all(z[k]['min_cosine']>.99 for k in ('triple','combined'))
        else:
            assert not z['sanity'] and not z['registered_default_pass'] and z['matched_control_pass']
