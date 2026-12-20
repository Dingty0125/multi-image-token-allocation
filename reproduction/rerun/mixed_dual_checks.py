"""Separate grade checks for both defaults and both matched-backend probes in the amended 7B dev run."""
from collections import Counter
from .encoding import validate_level,geo,compare,metric
from mixed_controls import CONTROL,EXTRA,preflight,require_match,contract,REFS,COORDS


def pair_flags(u,v,grade):
    # Keep extra source-level flags even when both responses receive the same grade.
    return dict(pairs=1,first=int(u['tokens'][0]!=v['tokens'][0]),
                sequence=int(u['tokens']!=v['tokens']),trace=int(u!=v),
                text=int(u['pred']!=v['pred']),length=int(u['generated']!=v['generated']),
                value=int(grade(u['pred'])[0]!=grade(v['pred'])[0]),
                grade=int(grade(u['pred'])[1]!=grade(v['pred'])[1]),
                exact=int(grade(u['pred'])[2]!=grade(v['pred'])[2]),
                tie_a=int(0 in u['gaps']),tie_b=int(0 in v['gaps']),
                cap_a=int(u['capped']),cap_b=int(v['capped']))


def replays(item,n):
    assert item.keys()=={'before','after','math','repetitions','rows'}
    for k in ('before','after','math'):geo.check_sha(item[k])
    assert item['before']==item['after'] and item['rows']==n and item['repetitions']==2


def development(s,key,payload,stats):
    assert key=='mxsm7' and s['development_control']==CONTROL
    refs=preflight(s,payload['diagnostic'])
    assert not (set(REFS[1:]) & (set(stats)-{'combined','triple'}))
    stats.update(three_math=Counter(),combined_math=Counter(),low=[],matched=0,
                 effects={name:Counter() for name in (*REFS[1:],'three_defaults_math',
                          'combined_defaults_math','sole_defaults_math')})
    return refs


def supplement(s,level,n,seq,grade,stats):
    assert n in (14,16) and level['k']==(96 if n==16 else 384)
    replays(level['replayed'],n)
    geo.direct(level['math'],n,seq,s['eos'])
    for j,(u,v) in enumerate(zip(level['direct']['answers'],level['math']['answers'],strict=True)):
        stats['effects']['combined_defaults_math'].update(pair_flags(u,v,grade))
        if j>=12:stats['effects']['sole_defaults_math'].update(pair_flags(u,v,grade))


def verify_bank(s,level,step,v,full_len,stats,location,ix,grade,reference):
    assert s['model']=='7b' and s['smoke'] and s['development_control']==CONTROL
    assert tuple(location)==COORDS[stats['matched']]
    require_match(step['evidence'],reference,location)
    stats['matched']+=1
    replays(step['replayed'],3)
    signed=step['evidence']
    assert step['replayed']['before']==signed['hashes']['triple']
    assert step['replayed']['math']==signed['hashes']['three_math']
    anchors=step['anchors']
    assert set(anchors)=={'cos','top','direct','reverse'}
    assert set(step['three_math'])=={'cos','top','direct'}
    assert set(step['combined'])==set(step['combined_math'])=={'cos','top'}
    # Validate the actual KV bank, complete reversed split, and the strict three-row math reference.
    strict=dict(step['three_math'],reverse=anchors['reverse'])
    validate_level(dict(step,anchors=strict),v,s,full_len)
    geo.direct(anchors['direct'],3,full_len-768+v['k'],s['eos'])
    default=anchors['direct']['answers']
    forced=step['three_math']['direct']['answers']
    for u,q in zip(default,forced,strict=True):
        stats['effects']['three_defaults_math'].update(pair_flags(u,q,grade))
    for name,check,reference_rows in (
            ('triple',anchors,default),('three_math',step['three_math'],forced),
            ('combined',step['combined'],level['direct']['answers'][ix]),
            ('combined_math',step['combined_math'],level['math']['answers'][ix])):
        assert contract(signed,name)=={k:check[k] for k in ('cos','top')}
        for n,(j,t,y,a,r) in enumerate(zip([0,3,6],check['top'],check['cos'],reference_rows,
                                         signed['tests'][name],strict=True)):
            assert type(t)==bool and y==r['cos']
            x=step['outputs'][j]
            assert r['first']==[x['tokens'][0],a['tokens'][0]]
            if y<=.99:
                assert name in ('triple','combined') and t
                stats['low'].append(dict(path=name,row=location+[n],cos=y))
            compare(stats,name,x,a,t,y,location+[n],grade)
            stats['effects'][name].update(pair_flags(x,a,grade))


def decision(stats):
    if not __debug__:
        raise RuntimeError('development decisions require assertions enabled')
    assert stats['official']==8 and stats['matched']==64
    assert stats['misses']==0 and stats['replay_drift']['trace']==0 and stats['replay_drift']['rows']==168
    assert len(stats['low'])==2
    for name in REFS[1:]:
        m=stats[name]
        group=stats['effects'][name]
        assert m['comparisons']==group['pairs']==192
        for t in ('first','text','length','value','grade','exact'):assert group[t]==m[t]
        assert (m['min_cosine']>.99)==(name in ('three_math','combined_math'))
    for k,j in [('three_defaults_math',192),('combined_defaults_math',240),('sole_defaults_math',48)]:
        assert stats['effects'][k]['pairs']==j
    assert stats['three_math']['first']==0 and stats['combined_math']['first']==3
    assert stats['triple']['first']==2 and stats['combined']['first']==1
    stats.update(registered_default_pass=not stats['low'],matched_control_pass=True,control=CONTROL)
    return False  # The registered 7B default comparison did not pass.

