"""Independent, stock multimodal generation on the complete prompt for an unpruned development check."""
import torch
from transformers import GenerationConfig
from bundle_pack import user_template
from cord_pack import bits
def official(eng,images,prompt,smol,b,answer,limit=24):
    s=user_template(eng,prompt,2)
    photos=[images] if smol else images
    args={} if smol else dict(do_resize=False)
    p=eng.proc(text=[s],images=photos,return_tensors='pt',padding=False,**args)
    assert torch.equal(p.input_ids,b.ids.cpu()) and p.attention_mask.min()==1
    dev=eng.device
    batch={k:v.to(dev) for k,v in p.items()}
    x={};seen=[]
    def capture(layer,a,kw):
        act=kw.get('position_ids')
        if seen:
            assert kw['input_ids'].shape[-1]==1 if kw.get('input_ids') is not None else kw['inputs_embeds'].shape[1]==1
            if act is not None:
                ref=b.pos[:,:,-1:]+len(seen)
                assert torch.equal(act,ref[0]) if smol else torch.equal(act[-3:],ref)
            else:assert smol
        seen.append(act is not None)
        if not x:
            z=kw['inputs_embeds']
            x['official']=z.detach().clone()
            pos=kw.get('position_ids')
            if pos is not None:
                x['positions']=pos.detach().clone()
    lm=eng.net.model.text_model if smol else eng.net.model.language_model
    hook=lm.register_forward_pre_hook(capture,with_kwargs=True)
    eos=eng.eos
    cfg=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=limit,use_cache=True,
       eos_token_id=eos,pad_token_id=eng.tokenizer.pad_token_id if eng.tokenizer.pad_token_id is not None else eos[0],
       return_dict_in_generate=True,output_logits=True)
    try:y=eng.net.generate(**batch,generation_config=cfg,use_model_defaults=False)
    finally:hook.remove()
    assert torch.equal(y.sequences[:,:b.ids.shape[1]],b.ids)
    generated=y.sequences[:,b.ids.shape[1]:]
    assert generated.shape[1]==len(y.logits)==len(seen)
    ref=eng.unpack(generated)[0]
    top=y.logits[0].float()
    assert torch.equal(torch.stack([q.argmax(-1) for q in y.logits],dim=1),generated)
    z=x['official']
    assert z.shape==b.x.shape and z.dtype==b.x.dtype
    assert torch.equal(z[:,b.non],b.x[:,b.non])
    a,b0=z[:,b.vi].float().flatten(),b.x[:,b.vi].float().flatten()
    vis=float(torch.nn.functional.cosine_similarity(a,b0,dim=0))
    assert vis>.999
    pos=x.get('positions')
    if pos is None:
        assert smol and torch.equal(b.pos[0,0],torch.arange(b.x.shape[1],device=dev))
    elif smol:
        assert torch.equal(pos.reshape(-1),b.pos[0,0])
    else:
        assert pos.ndim==3 and pos.shape[0] in (3,4) and torch.equal(pos[-3:],b.pos)
    before=eng.prefill((b.x,b.pos))
    direct=before[0].float()
    greedy=eng.decode(before,limit)
    assert all(v==answer[k] for k,v in eng.unpack(greedy)[0].items())
    cos=float(torch.nn.functional.cosine_similarity(top,direct).item())
    assert cos>.99
    return dict(pred=ref,generated=generated[0].tolist(),manual=greedy[0].tolist(),
                top1=bool(top.argmax()==direct.argmax()),cos=cos,max_abs=float((top-direct).abs().max()),
                same=torch.equal(greedy,generated),exact_vision=torch.equal(z,b.x),visual_cos=vis,
                official_x=bits(z),manual_x=bits(b.x),pos_dims=list(pos.shape) if pos is not None else [],
                ids=bits(batch['input_ids']),eos=list(eos),steps=seen)

def controlled(decoder,eng,b,masks,mode,smoke,reverse=False):
    if not smoke:return decoder.decode(eng,b,masks,mode,False,reverse)
    p=b.sparse(masks[::-1] if reverse else masks)[1]
    cut=b.l-b.N+len(masks[0])
    is_s=b.N==810
    x=[]
    def observe(lm,args,kw):
        k=len(x)
        pos=kw['position_ids']
        ref=p[:,:,:cut] if k==0 else p[:,:,cut:] if k==1 else p[:,:,-1:]+k-1
        assert torch.equal(pos,ref[0] if is_s else ref)
        x.append(1)
    layer=eng.net.model.text_model if is_s else eng.net.model.language_model
    hook=layer.register_forward_pre_hook(observe,with_kwargs=True)
    try:y,c,logits=decoder.decode(eng,b,masks,mode,True,reverse)
    finally:hook.remove()
    assert len(x)==c['steps']+1
    c['position_calls']=len(x)
    return y,c,logits
