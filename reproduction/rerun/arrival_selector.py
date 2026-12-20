"""Rebuild question rankings, per-token scores, source links and display permutation checks."""
from collections import Counter,defaultdict
from math import isfinite,fsum
import numpy as np
from analysis import arrival_inputs as a
from . import arrival_layout as layout
from .arrival_layout import d,check_sha,bp


def requests(g,out):
    """Collapse exact question bytes, keeping every original annotation in its order."""
    unique={}
    for ref in g['items']:
        if len(g['items'])>1:assert ref['qlen']>0
        unique.setdefault(ref['qsha'],[]).append(ref)
    assert out['aliases']==[list(unique).index(t['qsha']) for t in g['items']]
    assert out['aliases']==d.distinct_requests(g)
    return list(unique.values())


def headers(records,refs):
    assert len(records)==len(refs)
    for x,ref in zip(records,refs,strict=True):
        assert ref and all(x['question_sha']==q['qsha'] for q in ref)
        for k in ('question_sha','raw','encoded'):check_sha(x[k])
        assert type(x['words']) is int and 0<x['words']<=512


def choices(bank,meta,m,smoke):
    rank=layout.ranks(meta,m,False,smoke)
    assert bank==d.selector(meta['weights'])
    for term,w in [('large',384),('small',192)]:
        assert bank[term]==[sorted(v[:w//m]) for v in rank]
        assert sum(map(len,bank[term]))==w


def pos_digest(bank,prefix):
    # Qwen development selector uses one image per row and 39 nonvisual positions.
    assert prefix==39
    full,vi,_=layout.qwen(1,prefix-21)
    non=np.setdiff1d(np.arange(full.shape[1]),vi)
    columns=[np.sort(np.r_[vi[np.array(v)-768*i],non]) for i,v in enumerate(bank)]
    return bp.fingerprint(np.stack([full[:,k] for k in columns],axis=1))


def likelihood(x,m,term,words,dev):
    assert x['aligned'] is True and x['steps']==words and 0<words<=512
    assert x['visual']==(384 if term=='large' else 192) and x['prefix']==39
    assert x['extra_text']==m*(x['prefix']+words)
    scores=x['scores']
    assert len(x['logp'])==len(scores)==m
    for s,L in zip(scores,x['logp'],strict=True):
        assert len(L)==words and all(isfinite(v) and v<=0 for v in L)
        assert abs(fsum(L)/words-s)<6e-6
    slot=a.chosen(scores,m)
    assert x['rank']==sorted(range(m),key=lambda i:-scores[i]) and x['rank'][0]==slot
    assert ('first_cos' in x)==dev
    if dev:assert .999<x['first_cos']<=1.00001
    return slot,int(scores.count(max(scores))>1)


def independent(x,ref,bank,position):
    assert ref['slot']==x['rank'][0]==a.chosen(ref['scores'],len(bank))
    assert ref['prefix']==x['prefix']+len(bank[0]) and ref['length']==ref['prefix']+x['steps']
    err=max(abs(v-w) for v,w in zip(ref['scores'],x['scores'],strict=True))
    assert err==ref['delta']<.002 and isfinite(ref['max_token']) and ref['max_token']>=0
    assert ref['pos']==position
    check_sha(ref['hidden'])
    return dict(error=err,word_error=ref['max_token'],first_cos=x['first_cos'])


def legacy(out,g,past,initial):
    assert g['pages']==initial['pages'] and out['metadata']==initial['metadata']
    assert out['metadata']['visual']==past['visual']
    assert out['bank']['large']==past['long']==initial['plan']['preview']
    assert out['bank']['small']==past['short']
    shorts={}
    for i,x,v,r in zip(out['aliases'],past['questions'],initial['questions'],g['items'],strict=True):
        row=out['target'][i]
        assert x['question_sha']==v['question_sha']==r['qsha']==row['question_sha']
        assert x['qid']==v['qid']==r['qid']
        assert x['large']==v['signals']['ll']==row['large']
        assert shorts.setdefault(i,x['small'])==x['small']
    return [shorts[j] for j in range(len(out['target']))]


def swapped(left,right):
    for k in ('visual','weights','vision'):
        assert left['metadata'][k]==right['metadata'][k][::-1]
    assert left['aliases']==right['aliases']
    for v,w in zip(left['target'],right['target'],strict=True):
        for term in ('large','small'):
            for k in ('scores','logp'):assert v[term][k]==w[term][k][::-1]
        for k in ('question_sha','raw','encoded','words'):assert v[k]==w[k]


def shared_text(out,identities,coincide):
    """Check prompt matches within a display, also after stripping and after tokenization."""
    by_field=('question_sha','raw','encoded')
    cache={}
    todo=out['target']+out['external']
    for row in todo:
        raw,enc,n=(row[t] for t in ('raw','encoded','words'))
        for key,value in [(('text',row['question_sha']),raw),(('strip',raw),enc),(('token',enc),n)]:
            assert identities.setdefault(key,value)==value
        for term in ('large','small'):
            if term in row:assert cache.setdefault((enc,term),row[term])==row[term]
    for k in by_field:
        for which in ('target','external'):
            count=Counter(row[k] for row in out[which])
            coincide[which+'.'+k]+=sum(v*(v-1)//2 for v in count.values())
        for j,ref in enumerate(out['external']):
            n=sum(v[k]==ref[k] for v in out['target'])
            if n:coincide['donor.'+k+'.'+str(j)]+=n


def selection(work,key,spec,groups,donors,refs):
    dev=spec['smoke']
    panel=spec['treatment']
    m=3 if panel=='triple' else 2
    assert spec['select']
    idx={v:i for i,v in enumerate(sorted(t['key'] for t in groups))}
    prefix=spec['source']
    identities={};coincide=Counter();counters=Counter()
    checks=[]
    views=[]
    elapsed=0.
    repeated_prefix={}
    for i,part in enumerate(groups):
        obj,past=layout.block(work,key,spec,i,part)
        elapsed+=obj['seconds']
        if panel=='window':swapped(*obj['galleries'])
        if panel=='double':
            assert past[prefix]['parent']==obj['parents']['mpp'+prefix[2:]]
        unit=sum(d.distinct_count(g) for g in part['galleries'])
        for j,(out,g) in enumerate(zip(obj['galleries'],part['galleries'],strict=True)):
            assert len(g['pages'])==m and len(set(g['pages']))==m
            choices(out['bank'],out['metadata'],m,dev)
            aliases=requests(g,out)
            headers(out['target'],aliases)
            headers(out['external'],[[r] for r in donors])
            shared_text(out,identities,coincide)
            if panel=='double':
                short=legacy(out,g,past[prefix]['galleries'][j],past['mpp'+prefix[2:]]['galleries'][j])
            controls=set()
            questions=[];outside=[];costs=[];scores=[]
            positions={k:pos_digest(v,39) for k,v in out['bank'].items()} if dev else {}
            for kind in ('target','external'):
                terms=['large'] if kind=='external' or panel=='double' else ['large','small']
                for t,c in enumerate(out[kind]):
                    assert set(c)=={'question_sha','raw','encoded','words',*terms}
                    info=dict(scores={},selector_text=c['large']['extra_text'])
                    for term in terms:
                        v=c[term]
                        slot,tie=likelihood(v,m,term,c['words'],dev)
                        assert info['selector_text']==v['extra_text']
                        info[term]=slot
                        info['scores'][term]=v['scores']
                        counters.update({kind+'.'+term:1,kind+'.'+term+'.tie':tie,
                                         kind+'.visual':v['visual'],kind+'.text':v['extra_text'],kind+'.rows':m})
                        if dev:
                            name=f'{kind}.{t}.{term}'
                            controls.add(name)
                            control=out['controls'][name]
                            checks.append(independent(v,control,out['bank'][term],positions[term]))
                            assert repeated_prefix.setdefault((i,j,term),control['hidden'])==control['hidden']
                    if kind=='external':
                        outside.append(info['large']);costs.append(info['selector_text'])
                        scores.append(info['scores']['large'])
                        continue
                    if panel=='double':
                        ix,tie=likelihood(short[t],m,'small',c['words'],dev)
                        assert short[t]['extra_text']==info['selector_text']
                        info['small']=ix
                        info['scores']['small']=short[t]['scores']
                        counters.update({'previous.small':1,'previous.small.tie':tie})
                    if not dev:
                        if panel=='window':
                            info['targets']=[g['pages'].index(q['pages'][0]) for q in aliases[t]]
                        else:
                            info['targets']=[refs[q['qid']]['page'] for q in aliases[t]]
                    questions.append(info)
            assert controls==set(out['controls']) and out['reversed']==len(controls)
            counters.update(unique=len(questions),questions=len(g['items']),reverse=len(controls),external=len(out['external']))
            number=idx[part['key']] if panel=='double' else i
            views.append(dict(group=number,gallery=len(views),display=j if panel=='window' else 0,
                         mass=len(questions)/unit,questions=questions,outside=outside,
                         outside_scores=scores,outside_text=costs,collision=spec['collision']))
    assert counters['external']==spec['external']==counters['external.large']
    assert counters['unique']==spec['unique'] and counters['questions']==spec['questions']
    assert counters['target.large']+counters['target.small']==spec['previews']
    assert len(views)==spec['galleries']
    stats=dict(key=key,groups=len(groups),galleries=len(views),seconds=elapsed,calls=spec['previews']+spec['external'],
               counters=dict(counters),coincide=dict(coincide),controls=checks)
    if dev:
        assert stats['calls']==counters['reverse']==len(checks)
        return None,stats
    assert not checks
    if panel!='window':
        hit=[j for j in range(32) if coincide['donor.question_sha.'+str(j)]]
        assert hit==([] if panel=='double' else [a.COLLISION])
    z=dict(key=key,panel=panel,order=spec['order'],version=1,views=views,
           diagnostics={k:v for k,v in stats.items() if k!='seconds'})
    assert a.selectors(z,panel)==views
    return z,stats
