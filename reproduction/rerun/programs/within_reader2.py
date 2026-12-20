"""Intervene on the probability split and amplitude on one reused image cache for all suffix calls."""
from torch.nn.attention import sdpa_kernel,SDPBackend
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import repeat_kv
import torch
from retained_bank import sources,fork
from coverage_reader import causal,check_cache
from within_design import PLAN,METRICS,CHECKS
from within_math2 import redistribute,BINS

NAME='private_within_prefix_v1'
class Exchange:
    def __init__(self,tags,mask,reverse):
        self.tags=tags
        self.mask=mask
        self.reverse=reverse
        self.errors=[]
        self.stats=[]
        self.cdfs=[]
        self.limits=torch.tensor(BINS,device=tags.device,dtype=torch.float32)
    def __call__(self,module,query,key,value,attention_mask,dropout=0.,scaling=None,**kw):
        assert not dropout and module.layer_idx==len(self.errors)
        assert attention_mask is self.mask and query.shape[2]==attention_mask.shape[-2]
        assert key.shape[2]==len(self.tags)==attention_mask.shape[-1]
        k=repeat_kv(key,module.num_key_value_groups)
        v=repeat_kv(value,module.num_key_value_groups)
        logits=(query.float()@k.transpose(-1,-2).float())*scaling
        logits+=attention_mask
        p,err,diag,counts=redistribute(logits,self.tags,self.reverse,self.limits)
        self.cdfs.append(counts)
        self.errors.append(err)
        self.stats.append(diag)
        out=(p@v.float()).to(query.dtype)
        return out.transpose(1,2).contiguous(),None

def decode(bank,b,reverse=False,limit=24):
    with sdpa_kernel(SDPBackend.MATH):
        return controlled(bank,b,reverse,limit)
def controlled(bank,b,reverse,limit):
    assert not bank.smol and len(bank.choices)==1 and 1<=limit<=24
    eng=bank.eng
    x,pos,tags,cut=sources(b,bank.choices)
    assert cut==bank.cut and torch.equal(tags,bank.tags)
    assert torch.equal(x[:,:cut],bank.x) and torch.equal(pos[:,:,:cut],bank.p)
    n=len(PLAN);L=x.shape[1];dev=x.device
    src=torch.where(tags[0]<0,-1,tags[0]//bank.n)
    tags=torch.nn.functional.pad(src,(0,L-cut),value=-1)
    assert (tags==0).sum()==(tags==1).sum()==144
    assert torch.equal(tags>=0,torch.nn.functional.pad(bank.tags[0]>=0,(0,L-cut)))
    mask=causal(L,cut,dev,torch.zeros((n,L),device=dev,dtype=torch.float32))
    offsets=L-mask.shape[-2]
    assert offsets==cut
    assert torch.equal(mask[:,0].isneginf(),(torch.arange(L,device=dev)[None,:]>
                       torch.arange(cut,L,device=dev)[:,None])[None].expand(n,-1,-1))
    cfg=eng.net.config.text_config
    assert cfg._attn_implementation=='sdpa' and NAME not in ALL_ATTENTION_FUNCTIONS
    depth=cfg.num_hidden_layers
    assert all(v.self_attn.config is cfg and v.attention_type=='full_attention'
               for v in eng.net.model.language_model.layers)
    idx=torch.zeros(n,device=dev,dtype=torch.long)
    cache=fork(bank.cache,idx)
    xx=x[:,cut:].expand(n,-1,-1).contiguous()
    pp=pos[:,:,cut:].expand(-1,n,-1).contiguous()
    exch=Exchange(tags,mask,reverse)
    ALL_ATTENTION_FUNCTIONS[NAME]=exch
    try:
        cfg._attn_implementation=NAME
        out=bank.call(mask,pp,inputs_embeds=xx,past_key_values=cache)
    finally:
        cfg._attn_implementation='sdpa'
        del ALL_ATTENTION_FUNCTIONS[NAME]
    assert len(exch.errors)==depth and len(exch.stats)==depth
    residual=torch.stack(exch.errors).amax(0)
    assert residual[4]==0 and residual[3]<5e-5 and residual[[0,1,2,5,6,7]].max()<5e-6,residual
    logits=out.logits[:,-1].float()
    assert torch.isfinite(logits).all()
    scores=logits.topk(2,-1).values
    first=logits.argmax(-1).tolist()
    margins=(scores[:,0]-scores[:,1]).tolist()
    finished=torch.zeros(n,dtype=torch.bool,device=dev)
    tokens=[]
    for step in range(limit):
        assert out.past_key_values.get_seq_length()==L+step
        y=out.logits[:,-1].argmax(-1,keepdim=True)
        tokens.append(y)
        for eos in eng.eos:finished|=y[:,0]==eos
        if step+1==limit or finished.all().item():break
        zero=torch.zeros((n,1,1,L+step+1),dtype=torch.float32,device=dev)
        out=bank.call(zero,pp[:,:,-1:]+step+1,input_ids=y,past_key_values=out.past_key_values)
    pairs=check_cache(bank.cache,out.past_key_values,cut,depth)
    ans=eng.unpack(torch.cat(tokens,dim=1))
    for q,z,y in zip(ans,margins,first,strict=True):q.update(margin=z,first=y)
    assert max(x['generated'] for x in ans)==len(tokens)
    dose=torch.stack(exch.stats).mean(0)
    assert dose.shape==(n,2,len(METRICS)) and torch.isfinite(dose).all()
    stats=dict(keys=pairs,depth=depth,seq=L,cut=cut,steps=len(tokens),calls=len(exch.errors),
               residual=residual.tolist(),dose=dose.tolist())
    total=torch.stack(exch.cdfs).sum(0)
    assert total.shape==(len(PLAN),2,len(BINS))
    assert (total[:,0,-1]==depth*cfg.num_attention_heads*(L-cut)).all()
    assert (total[:,1,-1]==depth*cfg.num_attention_heads).all()
    stats.update(cdf=total.tolist(),heads=cfg.num_attention_heads)
    return (ans[::-1],stats,logits.flip(0)) if reverse else (ans,stats,logits)


