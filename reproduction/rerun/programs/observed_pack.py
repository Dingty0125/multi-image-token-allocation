"""Original dual-chart prompts. No labels or source hints used to derive quotas or masks."""
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb as rope
from vtc.data import grid_image
from chart_vision import vision
from one_gallery import One
from retained_bank import Bank,run_verified
from cord_pack import bits
from observed_design import policy,recipe,NAMES
from bundle_pack import predict

def integer_rank(b):
    eng=b.eng;lm=eng.net.model.language_model
    d=lm.layers[0];a=d.self_attn
    h=d.input_layernorm(b.x)
    pos=lm.rotary_emb(h,b.pos)
    proj=lambda z:z(h).reshape(1,len(h[0]),-1,a.head_dim).transpose(1,2)
    q,key=rope(proj(a.q_proj),proj(a.k_proj),*pos,a.rope_scaling['mrope_section'])
    key=key[:,:,b.vi].repeat_interleave(a.num_key_value_groups,dim=1).float()
    means=[]
    for block in q[:,:,b.l:b.r].split(16,dim=2):
        p=((block.float()@key.transpose(-1,-2))*a.scaling).softmax(-1)
        means.append(p.mean((0,1)))
    wordmap=torch.cat(means)
    tokens=(wordmap.double()*2**36).round().long().sum(0)
    assert abs(float(tokens.sum())/2**36-(b.r-b.l))<1e-3
    return tokens.tolist()

def collect(eng,hw,pair,parent,smoke,fail):
    h,w=hw;n=h*w
    assert n==parent['layout']['n']
    imgs=[grid_image(v.image()) for v in pair]
    enc=[vision(eng,v,smoke) for v in imgs]
    parts=[v[0] for v in enc];visual=[bits(a) for a in parts]
    weights=[v[1].tolist() for v in enc]
    assert visual==parent['visual'] and weights==parent['weights']
    out=[]
    for i,(item,q) in enumerate(zip(pair,parent['questions'],strict=True)):
        assert q['row']==item.row and q['source']==i
        packs=[]
        for flip,old in enumerate(q['results']):
            t=1-2*flip
            b=One(eng,torch.cat(parts[::t]),h,w,item.prompt(),imgs[::t],smoke)
            assert b.user==old['user'] and old['flip']==flip
            assert all(b.checks[f]==old['pack'][f] for f in ('pos_sha','text_sha','start','end','full_len'))
            scores=integer_rank(b)
            entry=policy(scores,weights[::t],n)
            if entry['original']!=old['masks']['native'] or entry['masks'][2]!=old['masks']['balanced']:
                fail(dict(stage='mask',i=i,flip=flip,current=entry,parent=old['masks']['native']))
                raise ValueError('mask mismatch')
            packs.append((b,scores,entry))
        assert len(packs)==2
        for flip,(b,scores,entry) in enumerate(packs):
            plan=recipe(n,entry['quota'],packs[1-flip][2]['quota'])
            ids=entry['masks']
            unique=list(dict.fromkeys(tuple(r) for r in ids))
            remap=[unique.index(tuple(r)) for r in ids]
            collapsed=[(remap[j],a,b1) for j,a,b1 in plan]
            shared=Bank(eng,b,[list(r) for r in unique])
            y,c,z=run_verified(shared,b,collapsed,24,smoke,fail)
            duplicate=[(j,collapsed.index(r)) for j,r in enumerate(collapsed) if j!=collapsed.index(r)]
            c.update(rows=remap,replicates=[dict(pair=[j,k],equal=y[j]==y[k],
                 max_abs=float((z[j]-z[k]).abs().max())) for j,k in duplicate])
            baseline=predict(eng,b.sparse(ids),24)
            if smoke:
                u=eng.prefill(b.sparse(ids))[0].float()
                v=z[[0,5,9]]
                c.update(cos=torch.nn.functional.cosine_similarity(u,v).tolist(),
                      top=(u.argmax(1)==v.argmax(1)).tolist(),max_abs=(u-v).abs().amax(1).tolist())
                assert min(c['cos'])>.99
            out.append(dict(row=item.row,flip=flip,user=b.user,pack=b.checks,weights=scores,
                      policy=entry,grid=plan,check=c,persist=shared.persist,answers=dict(zip(NAMES,y,strict=True)),
                      original=baseline))
            del shared
    return dict(visual=visual,hw=hw,reads=out)
