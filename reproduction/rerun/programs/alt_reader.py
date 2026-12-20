"""Single-axis rotary positions and explicit attention masks on the SmolVLM2 text model."""
import torch
from mass_design import ACTIVE,ZERO
from natural_design import axes
from natural_mass import aligned,allocate_mask,causal_checks,exact

def decode(eng,b,choices,mode,smoke=False,reverse=False,maxlen=24):
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return _controlled(eng,b,choices,mode,smoke,reverse,maxlen)

def _controlled(eng,b,choices,mode,smoke,reverse,maxlen):
    assert mode in ACTIVE and 1<=maxlen<=32
    k=len(choices[0])
    grid=axes(k)[::-1] if reverse else axes(k)
    if reverse:choices=choices[::-1]
    x,pos,tags,cut=aligned(b,choices,grid)
    # For full-prefix weighting start at 1. The first query is a text cell and cannot attend to any vision.
    start=cut if mode=='text' else 1
    mask,v=allocate_mask(tags,start,grid,k)
    B,L=x.shape[:2]
    if smoke:causal_checks(mask,v,tags,start,grid,k)
    basis=torch.tensor([0,0,0,4,4,4,8,8,8],device=x.device)
    cfg=eng.net.config.text_config
    assert cfg._attn_implementation=='sdpa'
    depth=cfg.num_hidden_layers
    layers=eng.net.model.text_model.layers
    assert len(layers)==depth and pos[0].equal(pos[1]) and pos[0].equal(pos[2])
    controls={'seen':0}
    def only(module,args,kw):
        if kw['attention_mask'] is not controls['mask']:raise AssertionError('attention mask was replaced')
        controls['seen']+=1
    hooks=[layer.self_attn.register_forward_pre_hook(only,with_kwargs=True) for layer in layers] if smoke else []
    def step(m,**args):
        if smoke:controls['mask']=m
        args['position_ids']=args['position_ids'][0]
        return eng.net(**args,attention_mask=m,use_cache=True,return_dict=True,logits_to_keep=1)
    try:
        # Match the batch shapes across protocols. For post-gallery readers fan out one
        # neutral cache per n from the same n=m row. Never rely on bitwise equality of
        # two separate numerical evaluations, even when their inputs agree.
        first=step(mask[:,:,:cut,:cut].contiguous(),inputs_embeds=x[:,:cut].contiguous(),position_ids=pos[:,:,:cut].contiguous())
        cache=first.past_key_values
        assert cache.get_seq_length()==cut
        if mode=='text':
            assert all(grid[j][0]==grid[j][1] for j in ZERO)
            cache.batch_select_indices(basis)
        out=step(mask[:,:,cut:,:].contiguous(),inputs_embeds=x[:,cut:].contiguous(),
                 position_ids=pos[:,:,cut:].contiguous(),past_key_values=cache)
        pairs=exact(out.past_key_values,cut,depth) if mode=='text' else 0
        if mode=='text':assert pairs==2*depth
        scores=out.logits[:,-1].float()
        assert torch.isfinite(scores).all()
        top=scores.topk(2,dim=-1).values
        margin=(top[:,0]-top[:,1]).tolist()
        pos0=pos[:,:,-1:]
        finished=torch.zeros(B,dtype=torch.bool,device=x.device)
        ids=[]
        for i in range(maxlen):
            assert out.past_key_values.get_seq_length()==L+i
            y=out.logits[:,-1].argmax(-1,keepdim=True)
            ids.append(y)
            for eos in eng.eos:finished |= y[:,0]==eos
            if i==maxlen-1 or finished.all().item():break
            nxt=torch.nn.functional.pad(v,(0,i+1))[:,None,None,:].contiguous()
            if smoke:
                assert torch.equal(nxt[:,0,0,:L],v) and torch.count_nonzero(nxt[...,L:])==0
                assert nxt.shape==(9,1,1,L+i+1)
            out=step(nxt,input_ids=y,past_key_values=out.past_key_values,position_ids=pos0+i+1)
        ans=eng.unpack(torch.cat(ids,1))
        for q,z in zip(ans,margin,strict=True):q['margin']=z
        if smoke:assert controls['seen']==depth*(1+len(ids))
    finally:
        for hook in hooks:hook.remove()
    probes=dict(keys=pairs,depth=depth,seq=L,cut=cut,steps=len(ids),instrumented=controls['seen'])
    return ans[::-1] if reverse else ans,probes,scores.flip(0) if reverse else scores





