"""An equation-level adaptation of DeFT (2609.34861, Eqs. 5–8) to multi-image Qwen2.5-VL."""
import math,torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb as rope
from cord_pack import bits

def vision(eng,img,smoke):
    H,W=img.height//28,img.width//28
    R=H*W
    vt=eng.net.model.visual
    layer=max(vt.fullatt_block_indexes)
    assert layer==len(vt.blocks)-1 and vt.spatial_merge_size==2
    m=vt.blocks[layer].attn
    inputs=eng.pixels(img)
    assert inputs[2]==(H,W)
    win=vt.get_window_index(inputs[1])[0].reshape(-1).to(dtype=torch.long,device=eng.device)
    assert torch.equal(win.sort().values,torch.arange(R,device=eng.device))
    inv=win.argsort()
    res={}
    def collect(a,args,kw):
        h=kw['hidden_states'] if 'hidden_states' in kw else args[0]
        cu=kw['cu_seqlens'] if 'cu_seqlens' in kw else args[1]
        assert h.shape[0]==4*R and cu.tolist()==[0,4*R]
        q,k,v=a.qkv(h).reshape(len(h),3,a.num_heads,a.head_dim).unbind(1)
        q,k=apply_rotary_pos_emb_vision(q,k,*kw['position_embeddings'])
        q=q.transpose(0,1);k=k.transpose(0,1);v=v.transpose(0,1)
        z=torch.zeros((a.num_heads,4*R),device=eng.device,dtype=torch.float)
        output=[]
        for block in q.split(192,dim=1):
            p=((block.float()@k.float().transpose(1,2))*a.scaling).softmax(-1)
            z+=p.sum(1)
            if smoke:output.append(p.to(v.dtype)@v)
        # Mean instead of sum inside equal-size 2x2 groups only rescales all scores.
        res['saliency']=z.mean(0).view(R,4).mean(1)[inv]
        assert abs(float(res['saliency'].mean())-1)<3e-5
        if smoke:
            y=torch.cat(output,dim=1).transpose(0,1).reshape(4*R,-1)
            res['calculated']=a.proj(y)
    def check(a,args,out):res['reference']=out
    def merge(a,args,out):res['merged']=out
    hooks=[m.register_forward_pre_hook(collect,with_kwargs=True)]
    if smoke:hooks+=[m.register_forward_hook(check),vt.merger.register_forward_hook(merge)]
    try:v=eng.encode(inputs).features.reshape(R,-1)
    finally:
        for h in hooks:h.remove()
    checks=dict(layer=layer,order_sha=bits(win),mean=float(res['saliency'].mean()))
    if smoke:
        assert torch.equal(v,res['merged'][inv])
        a,b=res['reference'].float(),res['calculated'].float()
        checks.update(merger=True,out_cosine=float(torch.nn.functional.cosine_similarity(a.flatten(),b.flatten(),dim=0)))
        assert checks['out_cosine']>.999
    return v,res['saliency'],checks
