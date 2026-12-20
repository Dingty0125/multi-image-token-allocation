"""A genuine two-axis intervention. Advice changes the softmax base measure, not the visual prefix."""
import math,torch
from mass_design import ACTIVE,ZERO,scale
from natural_design import axes

def allocate_mask(tags,cut,grid,k):
    # -1 text or separator, 0 and 1 are the two image-key types.
    B,L=tags.shape
    assert B==len(grid) and 0<cut<L
    dev=tags.device
    pair=torch.tensor([(*scale(n,m,k),0.) for n,m in grid],device=dev,dtype=torch.float32)
    v=pair.gather(1,torch.where(tags<0,2,tags))
    assert all(x==n for x,(n,m) in zip((tags==0).sum(1).tolist(),grid))
    mask=v[:,None,None,:].expand(-1,1,L,L).clone()
    mask[:,:,:cut,:]=0
    ids=torch.arange(L,device=dev)
    future=ids[None,:]>ids[:,None]
    mask.masked_fill_(future[None,None,:,:],-torch.inf)
    return mask,v

def aligned(b,choices,grid):
    x,pos=b.sparse(choices)
    dev=x.device
    keep=torch.tensor(choices,device=dev,dtype=torch.long)
    B=len(grid);L=x.shape[1]
    flat=torch.cat((b.vi[keep],b.non.expand(B,-1)),dim=1).sort(1).values
    tag=torch.full_like(b.ids[0],-1)
    pg=getattr(b,'active_pages',(0,1))
    assert b.N==b.pages*b.M and 0<=pg[0]<pg[1]<b.pages
    for group,page in enumerate(pg):
        tag[b.vi[b.M*page:b.M*(page+1)]]=group
    tags=tag[flat]
    k=len(choices[0])
    cut=b.l-b.N+k
    assert 0<k<=b.M
    assert torch.equal(flat[:,cut:],torch.arange(b.l,b.ids.shape[1],device=dev)[None].expand(B,-1))
    assert (tags[:,cut:]==-1).all()
    assert flat.shape==(B,L) and cut<L-2
    n0=torch.tensor([n for n,m in grid],device=dev)
    assert torch.equal((tags==0).sum(1),n0) and torch.equal((tags==1).sum(1),k-n0)
    for j in (0,3,6):
        assert grid[j][0]==grid[j+1][0]==grid[j+2][0]
        assert torch.equal(x[j:j+1].expand(3,-1,-1),x[j:j+3])
        assert torch.equal(pos[:,j:j+1].expand(-1,3,-1),pos[:,j:j+3])
    return x,pos,tags,cut

def exact(cache,cut,depth):
    # DynamicCache stores the physical (post-rotation) key and the projected value for every layer.
    flags=[]
    assert len(cache.layers)>=depth
    assert all(layer.keys is None and layer.values is None for layer in cache.layers[depth:])
    for layer in cache.layers[:depth]:
        for tensor in (layer.keys,layer.values):
            assert tensor.ndim==4 and tensor.shape[0]==9 and tensor.shape[2]>=cut
            v=tensor[:,:,:cut]
            flags.append((v.reshape(3,3,*v.shape[1:])==v[::3,None]).all())
    assert flags and torch.stack(flags).all().item()
    return len(flags)

def causal_checks(mask,v,tags,cut,grid,k):
    # Independent expected table from the two ordered visual runs.
    B,_,L,_=mask.shape
    assert B==len(grid)
    for j,(n,m) in enumerate(grid):
        raw=tags[j].tolist()
        assert [x for x in raw if x>=0]==[0]*n+[1]*(k-n)
        row=torch.tensor([0. if t<0 else math.log((m if t==0 else k-m)/(n if t==0 else k-n)) for t in raw],
                         dtype=torch.float32,device=tags.device)
        assert torch.equal(row,v[j])
        full=row[None].repeat(L,1)
        full[:cut]=0.
        full[torch.triu_indices(L,L,1,device=tags.device).unbind(0)]=-torch.inf
        assert torch.equal(full,mask[j,0])
        assert abs(float(v[j, tags[j]>=0].double().exp().sum())-k)<.0001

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
    layers=eng.net.model.language_model.layers
    assert len(layers)==depth and all(t.attention_type=='full_attention' for t in layers)
    controls={'seen':0}
    def only(module,args,kw):
        if kw['attention_mask'] is not controls['mask']:raise AssertionError('attention mask was replaced')
        controls['seen']+=1
    hooks=[layer.self_attn.register_forward_pre_hook(only,with_kwargs=True) for layer in layers] if smoke else []
    def step(m,**args):
        if smoke:controls['mask']=m
        return eng.net(**args,attention_mask={'full_attention':m},use_cache=True,return_dict=True,logits_to_keep=1)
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




