"""Independent geometry, slot identities, stored cache and continuation invariants."""
from math import isfinite,prod
import numpy as np
from . import arrival_layout as base
from .score import read,plan,checked,check_modules
from .geometric import check_sha
from .arrival_layout import bp
import channel_design as d
from window_design import digest


def setup(work,key):
    check_modules()
    for step in plan([key]):checked(step,work)
    spec=read(work/key/'spec.json')
    original,old,_,refs=base.link_panel(work,spec['source'])
    for k in ('versions','revisions','index','eos','cap','smoke','split','model','blocks'):
        assert spec[k]==original[k]
    assert original['backend']=='default_sdpa' and spec['backend']=='math_sdpa_split'
    assert spec['sources'].keys()==original['sources'].keys()|set(d.FILES)
    assert original['sources'].items()<=spec['sources'].items()
    groups=d.population(read(work/'mp_data/index.json')['rows'],spec['smoke'])
    assert len(groups)==spec['blocks'] and digest(groups)==spec['order']
    if spec['smoke']:
        assert old[0]['key']==groups[0]['key']
        for g,o in zip(groups[0]['galleries'],old[0]['galleries'],strict=True):
            assert g['items'][:1]==o['items'] and g['pages']==o['pages']
    else:assert groups==old
    return spec,groups,refs


def layout(out,old,dev,m):
    assert set(out)=={'metadata','mask','bank','records','timing'}
    assert d.align(out,old,dev)
    masks=base.rebuild(out['metadata'],'window',4,False,dev)
    for k in d.ACTIONS:assert out['mask'][k]==masks[k]
    cost=out['timing']
    assert set(cost)=={'encode','prepare','prefill','continue_s','main','control'}
    assert all(isfinite(z) and z>=0 for z in cost.values()) and (cost['control']>0)==dev
    assert all(cost[s]>0 for s in cost if s!='control')
    assert abs(sum(cost[k] for k in ('encode','prepare','prefill','continue_s'))-cost['main'])<1.e-7
    bank=out['bank']
    depth,heads={'3':(36,2),'7':(28,4)}[m]
    assert set(bank)=={'layers','total_bytes','per_prefix','prefix','pos','source','cut'}
    assert bank['cut']==402 and len(bank['layers'])==depth
    for k in ('prefix','pos','source'):check_sha(bank[k])
    shape=[3,heads,402,128]
    for layer in bank['layers']:
        assert set(layer)=={'shape','keys','values'} and layer['shape']==shape
        for k in ('keys','values'):check_sha(layer[k])
    assert bank['total_bytes']==3*bank['per_prefix']==prod(shape)*depth*4
    p,vi,cut=base.qwen(2,1)
    tags=np.full(cut,-1,dtype='<i8')
    tags[vi]=np.arange(len(vi))
    allpos=[];source=[]
    for k in d.ACTIONS:
        keys=out['mask'][k]
        used=np.sort(np.r_[np.flatnonzero(tags<0),vi[keys]])
        assert len(used)==402
        allpos.append(p[:,used])
        source.append(tags[used])
        for r in out['records']:
            assert r['shapes'][k]['prefix']==bp.fingerprint(p[:,used])
    assert bank['pos']==bp.fingerprint(np.stack(allpos,1))
    assert bank['source']==bp.fingerprint(np.stack(source,0))
    return depth


def prompt(r,q,dev,out,eos,depth):
    assert set(r)=={'prompt','shapes','first','answers','checks'}|({'native','diagnostics','reverse'} if dev else set())
    x=r['prompt']
    assert x['question_sha']==q['qsha'] and x['pack'].get('ids',False)==dev
    for k in ('ids_sha','input_sha','user_sha','raw','encoded','question_sha'):check_sha(x[k])
    check_sha(r['first'])
    assert 0<x['words']<=512 and x['user_count']>0
    rec=dict(**x,answers=out['mask'],shapes=r['shapes'])
    extra=base.positions(rec,out['metadata'],2,False,out['mask'])
    assert len(r['answers'])==9
    calls=[bp.trace(t,eos) for t in r['answers']]
    steps=max(v['generated'] for v in calls)
    expected=dict(layers=depth,verified=2*depth,cut=402,seq=extra+384,hooks=depth*steps,steps=steps,
                  active=[[n,384-n] for n in (48,192,336) for _ in range(3)])
    assert expected==r['checks']
    if dev:
        assert r['reverse'] is True and set(r['native'])==set(r['diagnostics'])==set(d.ACTIONS)
        for k,t in r['diagnostics'].items():
            check_sha(t['first'])
            assert set(t)=={'cosine','maximum','first'}
            assert .99<t['cosine']<=1.00001 and isfinite(t['maximum']) and t['maximum']>=0
            bp.trace(r['native'][k],eos)
    return extra,calls


def same(left,right):
    for k in ('weights','visual','vision'):
        assert left['metadata'][k]==right['metadata'][k][::-1]
    for a,b in zip(left['records'],right['records'],strict=True):
        assert all(a['shapes'][k][q]==b['shapes'][k][q] for k in d.ACTIONS for q in ('seq','cut'))
        assert {k:v for k,v in a['prompt'].items() if k!='input_sha'}=={k:v for k,v in b['prompt'].items() if k!='input_sha'}
    assert left['bank']['pos']==right['bank']['pos'] or left['mask']!=right['mask']
