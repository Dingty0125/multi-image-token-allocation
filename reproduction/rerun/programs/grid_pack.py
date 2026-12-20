"""Read unweighted and split masks for four isometric conventions. Native image coordinates are unchanged."""
from hashlib import sha256
from one_gallery import One
from retained_bank import Bank
from polar_design3 import layout
from geometric_pack import path
from encoding_run import joint,checked_official
from mixed_pack import direct,split
from grid_design import TAGS,design


def run(e,imgs,enc,qs,prior,layout_ref,dev,state):
    state.update(gate='joint_images')
    a,z,meta=joint(e,imgs,qs[0][1],enc,dev)
    assert meta==prior['meta']==layout_ref['meta']
    cfg=design()
    assert [v['images'][:3] for v in cfg]==[v['images'][9:12] for v in prior['configs']]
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
            ref=layout_ref['answers'][j]
            assert ref['pack']==old['pack'] and ref['key']==j
            solo=One(e,a,*layout('cord'),text,imgs,True)
            full=path(e,1,(b.x,b.pos),True)
            state.update(gate='stock',manual=full,expected=ref['full']['joint'],archived_control=ref['calibration'])
            stock=checked_official(e,imgs,text,solo,b,full['answers'][0])
            assert full==ref['full']['joint'] and stock['stock']['generated']==full['answers'][0]['tokens']
            assert stock['stock']['max_abs']==0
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
            for i,tag in enumerate(TAGS):
                s=slice(3*i,3*i+3)
                state.update(tag=tag,gate='bank')
                if not j:banks[k,tag]=Bank(e,b,masks[s])
                results[tag]=split(e,b,banks[k,tag],masks[s],v['schedule'],dev,t[s] if dev else None,state)
            levels.append(dict(k=k,direct=ordinary,results=results))
        answers.append(dict(key=j,prompt_sha=h,user_sha=u,pack=b.checks,levels=levels,sanity=sanity))
    return dict(meta=meta,configs=cfg,answers=answers)
