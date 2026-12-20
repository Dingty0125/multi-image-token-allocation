"""Score one natural user question on each page of the current document. No prompts pooled."""
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb as rope
from vtc.engine import View
from cord_pack import encode
from mp_design import ranking

def view(values,ids,h,w):
    v=torch.tensor(ids,dtype=torch.long,device=values.device)
    assert v.ndim==1
    ix=v%(h*w)
    assert (v//(h*w)).unique().numel()==1 and (ix[1:]>ix[:-1]).all()
    return View(values[v],torch.stack((ix//w,ix%w)),max(h,w))

def likelihood(eng,values,masks,h,w,text,instruction,smoke=False):
    # The last prefill row and all but the final target row predict the requested question tokens.
    n=len(masks)
    assert all(len(a)==len(masks[0]) for a in masks)
    prefix=eng.template(instruction)
    ids=encode(eng,text)
    assert ids and len(ids)<=512
    aligned=encode(eng,prefix+text)==encode(eng,prefix)+ids
    target=torch.tensor(ids,device=values.device,dtype=torch.long)
    add=eng.net.get_input_embeddings()(target)
    size=len(ids)
    logs=[];check=1.
    for j in range(0,n,4):
        vv=[view(values,ids0,h,w) for ids0 in masks[j:j+4]]
        x,p=eng.pack(eng.text(instruction),vv)
        seq=torch.cat((x,add.expand(len(vv),-1,-1)),1)
        pos=torch.cat((p,p[:,:,-1:]+torch.arange(1,size+1,device=values.device)[None,None,:]),-1)
        scores=eng.net(inputs_embeds=seq,position_ids=pos,use_cache=False,return_dict=True,
                logits_to_keep=size+1).logits[:,:size,:].float()
        norm=scores.log_softmax(-1)
        prob=norm.gather(-1,target.expand(len(vv),-1)[:,:,None])[:,:,0]
        assert torch.isfinite(prob).all()
        logs.append(prob)
        if smoke:
            before=eng.prefill((x,p))[0].float()
            check=min(check,float(torch.nn.functional.cosine_similarity(before,scores[:,0,:],dim=-1).min()))
            assert check>.999
        del scores,norm
    full=torch.cat(logs,0)
    scores=full.mean(1).tolist()
    pre=x.shape[1]-len(masks[0])
    result=dict(steps=size,prefix=pre,aligned=aligned,logp=full.tolist(),scores=scores,rank=ranking(scores),
            extra_text=n*(pre+size),visual=sum(map(len,masks)))
    if smoke:result.update(first_cos=check)
    return result

def binary(eng,values,masks,h,w,instruction):
    yes,no=[encode(eng,word) for word in ('Yes','No')]
    assert len(yes)==len(no)==1
    vv=[view(values,ids,h,w) for ids in masks]
    x,p=eng.pack(eng.text(instruction),vv)
    pair=eng.prefill((x,p))[0].float()[:,[yes[0],no[0]]]
    assert torch.isfinite(pair).all()
    scores=(pair[:,0]-pair[:,1]).tolist()
    return dict(visual=sum(map(len,masks)),extra_text=len(masks)*(x.shape[1]-len(masks[0])),
            yes_no=pair.tolist(),scores=scores,rank=ranking(scores))

def relevance(b,k,smoke=False):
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
    native=((wordmap.double()*2**36).round().long().sum(0).double())/(2**36*(b.r-b.l))
    unquant=wordmap.double().mean(0)
    quant=float((native-unquant).abs().max())
    assert quant<=2**(-36) and len(native)==b.N
    norm=lambda x:torch.nn.functional.normalize(x.float(),dim=-1)
    anchor=(norm(b.x[0,b.l:b.r])@norm(b.values).T).amax(0)
    def top(score):
        assert score.shape==(b.N,) and torch.isfinite(score).all()
        return sorted(score.argsort(descending=True,stable=True)[:k].tolist())
    out={name:top(v) for name,v in [('native',native),('anchor',anchor)]}
    checks=dict(quant=quant,delta=k-len(set(out['native'])&set(top(unquant))))
    if smoke:
        assert torch.equal(b.values,b.x[0,b.vi])
        assert len(native)==b.N and abs(float(native.sum())-1)<2e-5
        assert wordmap.shape[0]==len(b.user)
    return out,checks
