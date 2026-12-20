"""Verify all masks from the score traces. Retain every FP64 development discrepancy."""
from hashlib import sha256
from math import isfinite
import numpy as np
from . import arrival_layout as base
from .score import read,plan,checked,check_modules
from analysis import location_policy as policy
from .geometric import check_sha
import place_design as d


def verify_rank(row,dev):
    assert set(row)=={'raw','member','counts','scores','boundaries'}|({'fp64'} if dev else set())
    x=np.asarray(row['raw'])
    s=np.asarray(row['scores'])
    assert x.shape==(3,1536) and s.shape==(1536,) and np.isfinite(x).all() and np.isfinite(s).all()
    assert np.max(abs(x[:2]))<1.0001 and x[2].min()>=0 and x[2].max()<np.log(768)+.001
    assert len(row['member'])==1536 and all(type(k) is int and 0<=k<16 for k in row['member'])
    assert len(row['counts'])==2 and all(len(q)==16 and all(type(t) is int for t in q) for q in row['counts'])
    for page in (0,1):
        ids=row['member'][768*page:768*(page+1)]
        count=[ids.count(k) for k in range(16)]
        assert count==row['counts'][page] and sum(count)==768
        maximum=np.log(768./np.array([count[i] for i in ids]))
        assert np.all(x[2,768*page:768*(page+1)]<=maximum*1.0001+.00001)
    assert np.array_equal(x,x.astype('f')) and np.array_equal(s,s.astype('f'))
    # Re-standardization from recorded components in double precision also checks the global scope.
    rebuilt=sum((r-r.mean())/(((r-r.mean())**2).mean()**.5+1.e-6) for r in x)
    error=float(abs(rebuilt-s).max())
    assert error<=.001
    order=[sorted(range(j,j+768),key=row['scores'].__getitem__,reverse=True) for j in (0,768)]
    assert order==d.ranking(row['scores']) and d.boundaries(s,order)==row['boundaries']
    changed=None
    if dev:
        other=row['fp64']
        assert all(isfinite(v) and v>=0 for v in [*other['raw'],other['score']]) and len(other['raw'])==3
        assert len(other['swaps'])==len(other['boundaries'])==2
        swaps=0
        for j,(changes,gaps) in enumerate(zip(other['swaps'],other['boundaries'],strict=True)):
            assert set(changes)==set(gaps)=={'48','192','336'}
            for k,v in changes.items():
                assert isfinite(gaps[k]) and gaps[k]>=0 and sorted(set(v))==v and len(v)%2==0
                assert all(type(t) is int and 768*j<=t<768*(j+1) for t in v)
                assert len(set(order[j][:int(k)])^set(v))==int(k)
                swaps+=len(v)//2
        for i,a,b,gap in other['member']:
            assert row['member'][i]==a and 0<=b<16 and b!=a and gap>=0 and isfinite(gap)
        check_sha(other['order'])
        changed=dict(max_raw=max(other['raw']),max_score=other['score'],swaps=swaps,member=len(other['member']))
    return order,error,changed


def verify_masks(out,dev):
    sal=base.ranks(out['metadata'],2,False,dev)
    checks=[verify_rank(v,dev) for v in out['rankings']]
    assert len(checks)==4
    grouped=[('',sal)]+[(f'r{i}.',q[0]) for i,q in enumerate(checks)]
    bank={}
    for prefix,orders in grouped:
        for name,n in (('b384',192),('ratio0',336),('ratio1',48)):
            ids=sorted(orders[0][:n]+orders[1][:384-n])
            assert len(ids)==len(set(ids))==384
            bank[prefix+name]=ids
    assert tuple(bank)==policy.COLUMNS==d.COLUMNS
    if dev:bank['dense']=list(range(1536))
    assert bank==out['mask']==d.bank(out['metadata']['weights'],out['rankings'],dev)
    return bank,max(x[1] for x in checks),[x[2] for x in checks if dev]


def same_order(left,right):
    for key in ('weights','visual','vision'):
        assert left['metadata'][key]==right['metadata'][key][::-1]
    for x,y in zip(left['records'],right['records'],strict=True):
        for name in ('question_sha','raw','encoded','words','user_count','user_sha','pack','span',
                     'user_emb','tokens','token_set','ids_sha'):
            assert x[name]==y[name],name


def context(rec,q,smoke):
    assert rec['question_sha']==q['qsha']
    for k in ('ids_sha','input_sha','user_sha','raw','encoded','question_sha','user_emb','token_set'):
        check_sha(rec[k])
    left,right=rec['span']
    seq=rec['tokens']
    assert 0<rec['words']<=512 and rec['user_count']==len(seq)==right-left
    assert left==base.qwen(2,len(seq))[2] and rec['pack'].get('ids',False)==smoke
    assert rec['user_sha']==sha256(str(seq).encode('ascii')).hexdigest()
    assert all(type(t) is int and t>=0 for t in seq) and rec['token_set']==d.digest(sorted(set(seq)))
    assert right+5==rec['pack']['full_len']


def anchors(out,ref,dev):
    assert ref['metadata']==out['metadata'] and len(ref['records'])==(1 if dev else 4)
    terms=['b384','ratio0','ratio1']+(['dense'] if dev else [])
    for k in terms:assert ref['mask'][k]==out['mask'][k]
    for old,r in zip(ref['records'],out['records'][:len(ref['records'])],strict=True):
        for k in old:
            if k in ('answers','shapes'):
                assert all(old[k][label]==r[k][label] for label in terms)
            elif k!='controls':assert old[k]==r[k]
    return len(ref['records'])*len(terms)


def setup(work,key):
    check_modules()
    for step in plan([key]):checked(step,work)
    spec=read(work/key/'spec.json')
    prior=spec['source']
    original,old,_,refs=base.link_panel(work,prior)
    for k in ('versions','revisions','index','eos','cap','backend','smoke','split','model','blocks'):
        assert spec[k]==original[k]
    assert spec['sources'].keys()==original['sources'].keys()|set(d.FILES)
    assert original['sources'].items()<=spec['sources'].items()
    assert spec['columns']==list(policy.COLUMNS)
    groups=d.population(read(work/'mp_data/index.json')['rows'],spec['smoke'])
    assert len(groups)==spec['blocks'] and d.digest(groups)==spec['order']
    if not spec['smoke']:assert groups==old
    else:
        assert old[0]['key']==groups[0]['key']
        for g,o in zip(groups[0]['galleries'],old[0]['galleries'],strict=True):
            assert g['items'][:1]==o['items'] and g['pages']==o['pages']
    return spec,groups,refs
