"""Question-specific RI priorities, crossed equal-count direct masks, and matched-prefix R controls."""
from hashlib import sha256
import torch
from cord_pack import bits
from one_gallery import One
from polar_design3 import layout
from geometric_pack import path
from retained_bank import Bank
from encoding_run import joint,checked_official
from mixed_pack import direct,split
from ri_design import (menu,transform,canonical,same_bag,priority,independent,design,
                       REPEATED,R_KEYS,WIDTHS,BAL)


def mask_hex(ids):
    # Each bit names a displayed visual site. Sequence order is strictly increasing.
    assert ids==sorted(set(ids)) and 0<=ids[0]<=ids[-1]<768
    return format(sum(1<<j for j in ids),'0192x')


def query_features(e,b):
    assert b.ids[0,b.l:b.r].tolist()==b.user
    q=b.x[0,b.l:b.r]
    assert torch.equal(q,e.net.get_input_embeddings().weight.index_select(0,b.ids[0,b.l:b.r]))
    assert q.dtype==torch.bfloat16 and torch.isfinite(q).all()
    return q.float().contiguous().cpu().numpy()


def run(e,imgs,enc,qs,prior,dev,state):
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
            levels=[]
            rec['levels']=levels
            for view,base,k in zip(cfg,prior['configs'],WIDTHS,strict=True):
                state.update(gate='masks',k=k,tag='all')
                x=view['images']
                assert view['k']==base['k']==k and view['schedule']==base['schedule']
                assert all(x[tag]==base['images'][idx] for tag,idx in REPEATED.items())
                assert tuple(x)==menu(k)
                for tag in BAL:assert sum(u<384 for u in x[tag])==k//2
                direct_out,logits=direct(e,b,[x[tag] for tag in menu(k)],dev,state)
                y=dict(k=k,direct=direct_out,split={})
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
                    y['split']=split(e,b,bank,ids,view['schedule'],dev,logits[ix] if dev else None,state)
                    del bank
                del logits
            entry[form]=rec
        records.append(entry)
    return dict(meta=meta,answers=records)
