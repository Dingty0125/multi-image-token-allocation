"""Additional math controls for the 7B mixed development example. No full-panel dispatch."""
from hashlib import sha256
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from one_gallery import One
from neighbor_reader import traced
from retained_bank import Bank,offsets
from polar_design3 import layout
from geometric_pack import path
from geometric_design import CAP
from encoding_run import joint,checked_official
from mixed_design import PAIRS,design
from mixed_controls import REFS,contract,require_match
from mixed_pack import direct
from mixed_diagnosis import sim,inputs_equal
from cord_pack import bits


def mirrored(e,b,ids,state):
    """Generate ordinary and math first logits from the same complete input and replay ordinary."""
    assert e.net.config.text_config._attn_implementation=='sdpa'
    state.update(variant='default')
    original,plain=direct(e,b,ids,True,state)
    state.update(variant='math',ordinary=original)
    with sdpa_kernel(SDPBackend.MATH):
        same_path,forced=direct(e,b,ids,True,state)
    state.update(variant='replay',supplement=same_path)
    replay,test=direct(e,b,ids,True,state)
    state.update(gate='default_after_math',after=replay)
    assert original==replay and torch.equal(plain,test)
    repeated=dict(before=bits(plain),after=bits(test),math=bits(forced),repetitions=2,rows=len(ids))
    assert repeated['before']==repeated['after']
    return original,plain,same_path,forced,repeated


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
    point=(state['display'],state['prompt'],state['k'],state['tag'])
    values=dict(split=first,triple=d,three_math=m,combined=actual,combined_math=extra)
    assert tuple(values)==REFS
    evidence=dict(point=list(point),x=bits(physical[0]),positions=bits(physical[1]),
                  hashes={name:bits(y) for name,y in values.items()},
                  tests={name:sim(first,values[name]) for name in REFS[1:]})
    state.update(gate='diagnostic',reference=ref,observed=evidence)
    require_match(evidence,ref,point)
    original=dict(**contract(evidence,'triple'),reverse=rev,direct=raw)
    supplemental=dict(**contract(evidence,'three_math'),direct=matched)
    return dict(kv=bank.persist,outputs=x['answers'],check=x['check'],anchors=original,
                combined=contract(evidence,'combined'),three_math=supplemental,
                combined_math=contract(evidence,'combined_math'),evidence=evidence,replayed=replayed)


def run(e,imgs,enc,qs,prior,dev,state,references):
    assert dev and state['reader']=='7b'
    state.update(gate='joint_images')
    a,z,meta=joint(e,imgs,qs[0][1],enc,dev)
    assert meta==prior['meta']
    cfg=design([v[1].tolist() for v in enc])
    assert [v['images'][:3] for v in cfg]==prior['masks']
    banks={}
    answers=[]
    for (j,text),old in zip(qs,prior['answers'],strict=True):
        state.update(gate='packing',prompt=j,k=None,tag=None)
        if dev:state.update(completed=answers)
        b=One(e,z,*layout('cord'),text,imgs,dev)
        h=sha256(text.encode()).hexdigest()
        u=sha256(str(b.user).encode('ascii')).hexdigest()
        assert j==old['key'] and h==old['prompt_sha'] and u==old['user_sha']
        assert b.checks==old['pack']
        sanity={}
        if dev:
            state.update(gate='uncompressed')
            solo=One(e,a,*layout('cord'),text,imgs,True)
            full=path(e,1,(b.x,b.pos),True)
            state.update(gate='stock',manual=full,expected=old['full']['joint'],archived_control=old['calibration'])
            stock=checked_official(e,imgs,text,solo,b,full['answers'][0])
            assert full==old['full']['joint'] and stock['stock']['generated']==full['answers'][0]['tokens']
            assert stock['stock']['max_abs']==0
            sanity=dict(full=full,official=stock)
        levels=[]
        for v in cfg:
            k=v['k']
            masks=v['images']
            state.update(k=k,tag='all',gate='ordinary')
            if dev:state.update(levels=levels)
            full_batch=b.sparse(masks)
            ordinary,t,matched,math_t,replayed=mirrored(e,b,masks,state)
            state.update(combined=ordinary,combined_math=matched)
            results={}
            if dev:state.update(completed_banks=results)
            for i,tag in enumerate(PAIRS):
                s=slice(3*i,3*i+3)
                state.update(tag=tag,gate='bank')
                if not j:banks[k,tag]=Bank(e,b,masks[s])
                ref=references[state['display'],j,k,tag]
                results[tag]=checked_bank(e,b,banks[k,tag],masks[s],v['schedule'],t[s],math_t[s],
                                          full_batch,s,state,ref)
            levels.append(dict(k=k,direct=ordinary,math=matched,results=results,replayed=replayed))
        answers.append(dict(key=j,prompt_sha=h,user_sha=u,pack=b.checks,levels=levels,sanity=sanity))
    return dict(meta=meta,configs=cfg,answers=answers)
