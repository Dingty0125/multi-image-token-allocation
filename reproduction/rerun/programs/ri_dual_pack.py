"""Question-specific RI priorities, crossed equal-count direct masks, and matched-prefix R controls."""
from hashlib import sha256
import torch
from cord_pack import bits
from one_gallery import One
from polar_design3 import layout
from geometric_pack import path
from retained_bank import Bank
from encoding_run import joint,checked_official
from mixed_pack import direct
from ri_design import (menu,transform,canonical,same_bag,priority,independent,design,
                       REPEATED,R_KEYS,WIDTHS,BAL)


from itertools import combinations
from mixed_diagnosis import inputs_equal,sim
from torch.nn.attention import sdpa_kernel,SDPBackend
from mixed_controls import REFS
from ri_controls import validate,form
from ri_pack import mask_hex,query_features
from neighbor_reader import traced
from geometric_design import CAP
from retained_bank import offsets

def mirror_record(state):
    assert list(map(float,state['max_gap']))==[0.]*len(state['top'])
    return dict(reverse=state['reversed'],top=state['top'],gaps=state['max_gap'])


def mirrored(e,b,ids,state):
    """Store the actual reverse records returned in state by each direct call."""
    assert e.net.config.text_config._attn_implementation=='sdpa'
    state.update(variant='default')
    first,plain=direct(e,b,ids,True,state)
    history={'native':mirror_record(state)}
    state.update(variant='math',ordinary=first,recorded=history)
    with sdpa_kernel(SDPBackend.MATH):
        extra,forced=direct(e,b,ids,True,state)
    history['math']=mirror_record(state)
    state.update(variant='replay',supplement=extra)
    replay,test=direct(e,b,ids,True,state)
    history['replay']=dict(forward=replay,**mirror_record(state))
    state.update(gate='default_after_math',after=replay)
    assert first==replay and torch.equal(plain,test)
    audit=dict(before=bits(plain),after=bits(test),math=bits(forced),
               repetitions=2,rows=len(ids),history=history)
    return first,plain,extra,forced,audit


def checked_bank(e,b,bank,ids,plan,actual,extra,full,window,state,ref):
    assert len(ids)==3 and bank.choices==ids
    rows=plan['outputs']
    ix=plan['anchors']
    assert ix==[0,3,6]
    order,bias,_=offsets(bank.tags,384,[rows[i] for i in ix],None)
    assert order.tolist()==[0,1,2] and not bias.count_nonzero()
    physical=b.sparse(ids)
    inputs_equal(physical,full,window)
    state.update(gate='split',rows=len(rows))

    def read(acts):
        first=[]
        def call():
            a,c,z=bank.run(b,acts,CAP,True)
            first.append(z)
            return a,c
        v=traced(e,call)
        assert len(first)==1 and first[0].argmax(-1).tolist()==[r['tokens'][0] for r in v['answers']]
        return v,first[0]

    x,z=read(rows)
    rev,t=read(rows[::-1])
    state.update(gate='split_reversal',split=x,back=rev,
                 split_max_gap=[str(float(v)) for v in (z-t.flip(0)).abs().amax(-1)])
    assert x['answers']==rev['answers'][::-1] and torch.equal(z,t.flip(0))
    assert x['check']==dict(rev['check'],active=rev['check']['active'][::-1])
    raw,d,matched,m,replayed=mirrored(e,b,ids,state)
    first=z[ix]
    point=(state['display'],state['prompt'],state['k'])
    values=dict(split=first,triple=d,three_math=m,combined=actual,combined_math=extra)
    assert tuple(values)==REFS
    evidence=dict(x=bits(physical[0]),positions=bits(physical[1]),
                  hashes={name:bits(y) for name,y in values.items()},
                  tests={p+'-'+q:sim(values[p],values[q]) for p,q in combinations(REFS,2)})
    state.update(gate='diagnostic',reference=ref,observed=evidence)
    validate(evidence,ref,point)
    original=dict(**form(evidence,'triple'),reverse=rev,direct=raw)
    supplemental=dict(**form(evidence,'three_math'),direct=matched)
    return dict(kv=bank.persist,outputs=x['answers'],check=x['check'],anchors=original,
                combined=form(evidence,'combined'),three_math=supplemental,
                combined_math=form(evidence,'combined_math'),evidence=evidence,replayed=replayed)


def run(e,imgs,enc,qs,prior,dev,state,refs):
    assert dev
    state.update(gate='joint_images')
    a,z,meta=joint(e,imgs,qs[0][1],enc,dev)
    assert meta==prior['meta']
    visual=z.float().contiguous().cpu().numpy()
    sal=[v[1].tolist() for v in enc]
    records=[]
    for (j,source),ref in zip(qs,prior['answers'],strict=True):
        state.update(completed=records)
        entry={}
        for form,text in (('A',source),('W',transform(source))):
            state.update(gate='packing',prompt=j,form=form,k=None,tag=None)
            if form=='W':assert canonical(text)==source
            b=One(e,z,*layout('cord'),text,imgs,dev)
            rec=dict(key=j,prompt_sha=sha256(text.encode()).hexdigest(),user=b.user,
                     user_sha=sha256(str(b.user).encode('ascii')).hexdigest(),
                     ids_sha=bits(b.ids),span=[b.l,b.r],pack=b.checks)
            if form=='A':assert all(rec[k]==ref[k] for k in ('key','prompt_sha','user_sha','pack'))
            state.update(current=entry,partial=rec,inspection=None)
            q=query_features(e,b)
            state.update(gate='priority')
            scores=priority(visual,q)
            rec['ri']=scores
            rec['fp64']=independent(visual,q,scores) if dev else {}
            cfg=design(sal,scores['scores'])
            rec['membership']=[{t:mask_hex(ids) for t,ids in v['images'].items()} for v in cfg]
            if form=='W' and j%2:
                state.update(gate='same_bag')
                previous=records[-1]['W']
                same_bag(previous['user'],b.user)
                assert previous['span']==rec['span'] and previous['pack']['pos_sha']==b.checks['pos_sha']
                assert previous['ri']==scores and previous['membership']==rec['membership']
            rec['full']={};rec['one']={};rec['official']={}
            if dev or form=='W':
                state.update(gate='full')
                rec['full']=path(e,1,(b.x,b.pos),dev)
                if dev:
                    state.update(gate='official')
                    solo=One(e,a,*layout('cord'),text,imgs,True)
                    rec['official']=checked_official(e,imgs,text,solo,b,rec['full']['answers'][0])
                    if form=='A':assert rec['full']==ref['sanity']['full']
            if form=='W':
                state.update(tag='whole_images',k=384)
                rec['one'],_=direct(e,b,[list(range(384)),list(range(384,768))],dev,state)
                rec['one_reverse']=mirror_record(state)
            levels=[]
            rec['levels']=levels
            for view,base,k in zip(cfg,prior['configs'],WIDTHS,strict=True):
                state.update(gate='masks',k=k,tag='all')
                x=view['images']
                assert view['k']==base['k']==k and view['schedule']==base['schedule']
                assert all(x[tag]==base['images'][idx] for tag,idx in REPEATED.items())
                assert tuple(x)==menu(k)
                for tag in BAL:assert sum(u<384 for u in x[tag])==k//2
                choices=[x[tag] for tag in menu(k)]
                if form=='A':
                    direct_out,logits,matched,second,replay=mirrored(e,b,choices,state)
                else:direct_out,logits=direct(e,b,choices,dev,state)
                y=dict(k=k,direct=direct_out,split={})
                if form=='W':y['reverse']=mirror_record(state)
                levels.append(y)
                state.update(gate='collisions',inspection=y)
                seen={}
                for tag,out in zip(menu(k),direct_out['answers'],strict=True):
                    key=tuple(x[tag])
                    assert out==seen.setdefault(key,out)
                if form=='A':
                    state.update(gate='fresh_bank',tag='RR')
                    ids=[x[tag] for tag in R_KEYS]
                    ix=[menu(k).index(t) for t in R_KEYS]
                    assert ix==[8,11,12]
                    bank=Bank(e,b,ids)
                    reference=refs[(state['display'],j,k)]
                    assert rec['membership'][len(levels)-1]==reference['masks']
                    y.update(math=matched,replayed=replay)
                    y['split']=checked_bank(e,b,bank,ids,view['schedule'],logits[ix],second[ix],
                                            b.sparse(choices),ix,state,reference)
                    del bank,second
                del logits
            entry[form]=rec
        records.append(entry)
    return dict(meta=meta,answers=records)

