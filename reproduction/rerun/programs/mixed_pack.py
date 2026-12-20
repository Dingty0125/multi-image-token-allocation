"""Cross priorities while keeping each direct path free of source-weight edits."""
from hashlib import sha256
import torch
from one_gallery import One
from neighbor_reader import traced
from retained_bank import Bank
from polar_design3 import layout
from geometric_pack import path
from geometric_design import CAP
from encoding_run import joint,checked_official
from mixed_design import PAIRS,design


def direct(e,b,choices,dev,state):
    state.update(gate='direct',rows=len(choices))
    def read(assign):
        begin=[]
        def take(_,args,out):
            if not begin:begin.append(out.logits[:,-1].detach().float().clone())
        hook=e.net.register_forward_hook(take) if dev else None
        try:
            out=path(e,len(assign),b.sparse(assign),dev)
        finally:
            if hook:hook.remove()
        return out,begin[0] if dev else None
    y,z=read(choices)
    if dev:
        rev,other=read(choices[::-1])
        state.update(gate='direct_reversal',direct=y,reversed=rev,
                     top=z.argmax(-1).tolist(),max_gap=[str(float(v)) for v in (z-other.flip(0)).abs().amax(-1)])
        assert y['check']==rev['check'] and y['answers']==rev['answers'][::-1]
        assert torch.equal(z,other.flip(0)) and torch.isfinite(z).all()
        assert z.argmax(-1).tolist()==[v['tokens'][0] for v in y['answers']]
    return y,z


def similarity(z,ref,state,gate):
    sim=torch.nn.functional.cosine_similarity(z,ref)
    state.update(gate=gate,rows=3,cos=[str(float(v)) for v in sim],left=z.argmax(-1).tolist(),right=ref.argmax(-1).tolist())
    assert sim.shape==(3,) and torch.isfinite(sim).all() and float(sim.min())>.99
    return dict(cos=sim.tolist(),top=(z.argmax(-1)==ref.argmax(-1)).tolist())


def split(e,b,bank,ids,plan,dev,actual,state):
    state.update(gate='split',rows=len(plan['outputs']))
    def read(acts):
        first=[]
        def call():
            a,c,z=bank.run(b,acts,CAP,dev)
            if dev:first.append(z)
            return a,c
        v=traced(e,call)
        return v,first[0] if dev else None
    x,z=read(plan['outputs'])
    info={}
    combined={}
    if dev:
        rev,t=read(plan['outputs'][::-1])
        state.update(gate='split_reversal',split=x,back=rev,
                     split_max_gap=[str(float(v)) for v in (z-t.flip(0)).abs().amax(-1)])
        assert x['answers']==rev['answers'][::-1] and torch.equal(z,t.flip(0))
        assert x['check']==dict(rev['check'],active=rev['check']['active'][::-1])
        raw,ref=direct(e,b,ids,True,state)
        first=z[plan['anchors']]
        combined=similarity(first,actual,state,'combined_cos')
        info=dict(**similarity(first,ref,state,'three_cos'),reverse=rev,direct=raw)
    return dict(kv=bank.persist,outputs=x['answers'],check=x['check'],anchors=info,combined=combined)


def run(e,imgs,enc,qs,prior,dev,state):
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
            sanity=dict(full=full,official=stock)
        levels=[]
        for v in cfg:
            k=v['k']
            masks=v['images']
            state.update(k=k,tag='all',gate='ordinary')
            if dev:state.update(levels=levels)
            ordinary,t=direct(e,b,masks,dev,state)
            if dev:state.update(combined=ordinary)
            results={}
            if dev:state.update(completed_banks=results)
            for i,tag in enumerate(PAIRS):
                s=slice(3*i,3*i+3)
                state.update(tag=tag,gate='bank')
                if not j:banks[k,tag]=Bank(e,b,masks[s])
                results[tag]=split(e,b,banks[k,tag],masks[s],v['schedule'],dev,t[s] if dev else None,state)
            levels.append(dict(k=k,direct=ordinary,results=results))
        answers.append(dict(key=j,prompt_sha=h,user_sha=u,pack=b.checks,levels=levels,sanity=sanity))
    return dict(meta=meta,configs=cfg,answers=answers)
