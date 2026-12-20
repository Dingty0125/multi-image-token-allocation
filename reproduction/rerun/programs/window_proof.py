"""Independent, stock multimodal generation on the complete prompt for an unpruned development check."""
import torch
from transformers import GenerationConfig
from bundle_pack import user_template
from cord_pack import bits
def official(eng,images,prompt,smol,b,answer,limit):
    assert limit==32 and len(images) in (2,3)
    s=user_template(eng,prompt,len(images))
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


def stock(e,images,prompt,b,smol,dense,trace):
    """Use the model's native joint image path for its stock comparison."""
    from one_gallery import One
    from mp_design import H,W
    from balanced_pack import answer
    m=len(images)
    assert m in (2,3) and b.N==m*(405 if smol else 768)
    if smol:
        full=b
        manual=dense
    else:
        t=user_template(e,prompt,m)
        packed=e.proc(text=[t],images=images,do_resize=False,padding=False,return_tensors='pt')
        vox=packed.pixel_values.to(e.device)
        grid=packed.image_grid_thw.to(e.device)
        assert grid.tolist()==[[1,2*H,2*W]]*m
        assert torch.equal(vox,torch.cat([e.pixels(img)[0] for img in images]))
        joint=torch.cat(e.net.get_image_features(vox,grid))
        full=One(e,joint,H,W,prompt,images,True)
        assert torch.equal(full.ids,b.ids) and torch.equal(full.pos,b.pos) and full.checks==b.checks
        manual=answer(e,(full.x,full.pos))
    trace.update(manual=manual,dense=dense)
    check=official(e,images,prompt,smol,full,manual,32)
    trace['stock']=check
    assert check['top1'] and check['cos']>.99 and check['same'] and check['exact_vision']
    assert check['generated']==check['manual']==manual['tokens']
    assert check['official_x']==check['manual_x']==bits(full.x)
    return dict(manual=manual,stock=check,stock_sha=bits(full.x))
