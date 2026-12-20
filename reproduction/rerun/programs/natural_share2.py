"""Share transfer for textual prefill. Batch contains its three untreated trajectories."""
import math,torch
from natural_design import axes as grid_axes
from natural_mass import aligned,exact
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import repeat_kv

MODES=('relative','total','joint','prior')
NAME='private_local_share_interchange_v1'
def axes(device):
    return (torch.tensor([0,0,0,4,4,4,8,8,8],device=device),
            torch.tensor([0,4,8,0,4,8,0,4,8],device=device))

def move(logits,groups,mode,self_index,donor_index,offsets):
    # logits are after rotary products, scaling and the additive causal mask.
    assert logits.shape[0]==9 and groups.shape==(9,logits.shape[-1])
    split=[]
    for key in (0,1,-1):
        blocked=(groups!=key)[:,None,None,:]
        split.append(logits.masked_fill(blocked,-torch.inf))
    # Keep both probabilities rather than subtracting a number close to one.
    a,b,t=[torch.logsumexp(m,-1) for m in split]
    if mode=='prior':
        a=a+offsets[:,0,None,None]
        b=b+offsets[:,1,None,None]
    v=torch.logaddexp(a,b)
    pair=torch.stack((v,t),dim=-1).softmax(-1)
    cond=torch.stack((a,b),dim=-1).softmax(-1)
    desired_v=pair if mode=='prior' else pair.index_select(0,donor_index if mode in ('total','joint') else self_index)
    desired_r=cond if mode=='prior' else cond.index_select(0,donor_index if mode in ('relative','joint') else self_index)
    weights=torch.cat((desired_v[...,:1]*desired_r,desired_v[...,1:]),-1)
    result=split[0].softmax(-1)*weights[...,0:1]
    for j in (1,2):result.addcmul_(split[j].softmax(-1),weights[...,j:j+1])
    mass=torch.stack([result.masked_fill((groups!=key)[:,None,None,:],0.).sum(-1) for key in (0,1,-1)],-1)
    err=(mass-weights).abs().amax()
    diag=(result[::4]-logits[::4].softmax(-1)).abs().amax()
    future=result.triu(logits.shape[-1]-logits.shape[-2]+1).abs().amax()
    own=weights.index_select(0,self_index)
    tv=(weights-own).abs().sum(-1)*0.5
    r=desired_r[...,0]
    vv=desired_v[...,0]
    stats=torch.stack((tv,weights[...,0]-own[...,0],vv-vv.index_select(0,self_index),
                        r-r.index_select(0,self_index),vv,r),-1)
    diagnostic=torch.stack((stats.mean((1,2)),stats[:,:,-1].mean(1)),1)
    return result,torch.stack((err,diag,future)),diagnostic

class Change:
    def __init__(self,tags,mode,mask):
        self.tags=tags
        self.mode=mode
        self.mask=mask
        self.indices=axes(tags.device)
        self.errors=[]
        self.stats=[]
        counts=torch.stack(((tags==0).sum(1),(tags==1).sum(1)),1).double()
        self.offsets=torch.log(counts.index_select(0,self.indices[1])/counts).float()
        assert torch.isfinite(self.offsets).all()
    def __call__(self,module,query,key,value,attention_mask,dropout=0.,scaling=None,**kw):
        assert not dropout and attention_mask is self.mask and module.layer_idx==len(self.errors)
        assert query.shape[2]==self.mask.shape[-2] and self.mask.shape[-1]==key.shape[2]
        k=repeat_kv(key,module.num_key_value_groups)
        v=repeat_kv(value,module.num_key_value_groups)
        logits=(query.float()@k.transpose(-1,-2).float())*scaling
        logits+=attention_mask
        w,e,a=move(logits,self.tags,self.mode,*self.indices,self.offsets)
        self.stats.append(a)
        self.errors.append(e)
        out=(w@v.float()).to(query.dtype)
        return out.transpose(1,2).contiguous(),None

def decode(eng,b,choices,mode,smoke=False,reverse=False,maxlen=24):
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return _controlled(eng,b,choices,mode,smoke,reverse,maxlen)

def _controlled(eng,b,choices,mode,smoke,reverse,maxlen):
    assert mode in MODES and 1<=maxlen<=32
    cells=grid_axes(len(choices[0]))
    grid=cells[::-1] if reverse else cells
    if reverse:choices=choices[::-1]
    x,pos,tags,cut=aligned(b,choices,grid)
    dev=x.device
    B,L=x.shape[:2]
    assert torch.equal(pos[:,:,cut:],pos[:,:1,cut:].expand(-1,B,-1))
    assert torch.equal(x[:,cut:],x[:1,cut:].expand(B,-1,-1))
    # Physical subsetting changes the image counts, never the total.
    ids=torch.arange(L,device=dev)
    full=torch.zeros((L,L),device=dev,dtype=torch.float32)
    full.masked_fill_(ids[None,:]>ids[:,None],-torch.inf)
    cfg=eng.net.config.text_config
    assert cfg._attn_implementation=='sdpa' and NAME not in ALL_ATTENTION_FUNCTIONS
    depth=cfg.num_hidden_layers
    assert all(layer.self_attn.config is cfg and layer.attention_type=='full_attention'
               for layer in eng.net.model.language_model.layers)
    def call(mask,**kw):
        return eng.net(attention_mask={'full_attention':mask},use_cache=True,return_dict=True,logits_to_keep=1,**kw)
    # Same prefix computation and diagonal fan-out as in mass_reader3.
    prefix=full[:cut,:cut][None,None].expand(B,-1,-1,-1).contiguous()
    start=call(prefix,inputs_embeds=x[:,:cut].contiguous(),position_ids=pos[:,:,:cut].contiguous())
    cache=start.past_key_values
    assert cache.get_seq_length()==cut
    cache.batch_select_indices(axes(dev)[0])
    qmask=full[cut:,:][None,None].expand(B,-1,-1,-1).contiguous()
    ch=Change(tags,mode,qmask)
    ALL_ATTENTION_FUNCTIONS[NAME]=ch
    try:
        cfg._attn_implementation=NAME
        out=call(qmask,inputs_embeds=x[:,cut:].contiguous(),position_ids=pos[:,:,cut:].contiguous(),past_key_values=cache)
    finally:
        cfg._attn_implementation='sdpa'
        del ALL_ATTENTION_FUNCTIONS[NAME]
    assert len(ch.errors)==depth
    error=torch.stack(ch.errors).amax(0).tolist()
    assert error[0]<5e-6 and error[1]<5e-5 and error[2]==0,error
    pairs=exact(out.past_key_values,cut,depth)
    assert pairs==2*depth
    assert out.past_key_values.get_seq_length()==L
    scores=out.logits[:,-1].float()
    assert torch.isfinite(scores).all()
    v=scores.topk(2,-1).values
    margins=(v[:,0]-v[:,1]).tolist()
    last=pos[:,:,-1:]
    finished=torch.zeros(B,dtype=torch.bool,device=dev)
    # Standard causal decoding, including a shared neutral mask to match the two-axis backend.
    tokens=[];first=scores.argmax(-1).tolist()
    for step in range(maxlen):
        assert out.past_key_values.get_seq_length()==L+step
        y=out.logits[:,-1].argmax(-1,keepdim=True)
        tokens.append(y)
        for eos in eng.eos:finished |= y[:,0]==eos
        if step+1==maxlen or finished.all().item():break
        zero=torch.zeros((B,1,1,L+step+1),dtype=torch.float32,device=dev)
        out=call(zero,input_ids=y,past_key_values=out.past_key_values,position_ids=last+step+1)
    assert len(ch.errors)==depth
    ans=eng.unpack(torch.cat(tokens,dim=1))
    for q,z,y in zip(ans,margins,first,strict=True):
        q.update(margin=z,first=y)
    dose=torch.stack(ch.stats).mean(0)
    assert dose.shape==(9,2,6) and torch.isfinite(dose).all() and dose[::4,:,:4].abs().max()==0
    if reverse:dose=dose.flip(0)
    probes=dict(dose=dose.tolist(),keys=pairs,depth=depth,seq=L,cut=cut,steps=len(tokens),calls=len(ch.errors),residual=error)
    return ans[::-1] if reverse else ans,probes,scores.flip(0) if reverse else scores



