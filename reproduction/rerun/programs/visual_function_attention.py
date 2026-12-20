"""The receiver keeps its conditional distributions within visual and nonvisual keys.
Only the two scalar mixture weights come from the designated reference trajectory.
"""
import torch
from transformers.integrations.sdpa_attention import repeat_kv

ATTENTION="paired_visual_share_function_v1"


def mixture(logits,visual,source):
    # logits include the intervention's coefficient offsets and the causal mask.
    assert logits.dtype==torch.float32 and logits.ndim==4
    assert visual.shape==(len(logits),logits.shape[-1]) and visual.dtype==torch.bool
    assert source.shape==(len(logits),) and source.dtype==torch.long
    gate=visual[:,None,None,:]
    # Center first so that even a large common offset does not affect the two-group softmax.
    centered=logits-logits.amax(-1,keepdim=True)
    vis=centered.masked_fill(~gate,-torch.inf)
    words=centered.masked_fill(gate,-torch.inf)
    zv=vis.logsumexp(-1)
    zw=words.logsumexp(-1)
    ordinary=torch.stack((zv,zw),-1).softmax(-1)
    goal=ordinary.index_select(0,source)
    result=vis.softmax(-1)*goal[...,0:1]
    result.addcmul_(words.softmax(-1),goal[...,1:2])
    return result,ordinary,goal


def reference64(logits,values,visual,source,probs,out,live):
    # Sample the first and last head and query on actual prefill and decode rows.
    # The included columns are the finite causal logits of each group. Normalize directly.
    ids=[0,-1] if logits.shape[2]>1 else [0]
    x=logits[:,[0,-1]][:,:,ids].double()
    vals=values[:,[0,-1]].double()
    active=visual[:,None,None,:]
    direct=x.softmax(-1)
    w=torch.zeros_like(x)
    for keep in (active,~active):
        desired=torch.where(keep,direct,0.).sum(-1,keepdim=True).index_select(0,source)
        z=torch.where(keep,x,-torch.inf)
        raw=(z-z.amax(-1,keepdim=True)).exp()
        w+=raw/raw.sum(-1,keepdim=True)*desired
    expected=w@vals
    real=probs[:,[0,-1]][:,:,ids].double()
    got=out[:,[0,-1]][:,:,ids].double()
    def maximum(t):
        return t.abs().masked_fill(~live[:,None,None,None],0.).amax()
    error=maximum(got-expected)
    return torch.stack((maximum(real-w),error,error/maximum(expected).clamp_min(1.0)))


class Enforce:
    def __init__(self,visual,first_image,source,depth,certify=False):
        self.certify=certify
        self.reference=[]
        self.first_image=first_image
        self.visual=visual
        self.source=source
        self.depth=depth
        self.step=None
        self.history=[]
        self.ordinary=source==torch.arange(len(source),device=source.device)
    def start(self,mask,same,live):
        assert self.step is None and mask.dtype==torch.float32
        count,_,length,width=mask.shape
        assert len(same)==len(live)==count==len(self.source)
        self.mask=mask
        self.active=torch.as_tensor(live,device=mask.device,dtype=torch.bool)
        self.common=torch.as_tensor(same,device=mask.device,dtype=torch.long)
        self.tags=torch.nn.functional.pad(self.visual,(0,width-self.visual.shape[1]),value=False)
        self.first=torch.nn.functional.pad(self.first_image,(0,width-self.visual.shape[1]),value=False)
        self.step=[]
    def __call__(self,module,query,key,value,attention_mask,dropout=0.,scaling=None,**kwargs):
        assert not dropout and scaling is not None
        assert attention_mask is self.mask and module.layer_idx==len(self.step)
        assert self.mask.shape==(len(self.source),1,query.shape[-2],key.shape[-2])
        expanded_key=repeat_kv(key,module.num_key_value_groups)
        expanded_value=repeat_kv(value,module.num_key_value_groups)
        logits=(query.float()@expanded_key.transpose(-1,-2).float())*scaling
        logits+=self.mask
        probs,base,goal=mixture(logits,self.tags,self.source)
        # A separate direct softmax checks every ordinary row, including the live donors.
        gate=self.tags[:,None,None,:]
        first=self.first[:,None,None,:]
        vis=probs.masked_fill(~gate,0.).sum(-1)
        other=probs.masked_fill(gate,0.).sum(-1)
        a=(vis-goal[...,0]).abs()
        b=(other-goal[...,1]).abs()
        unity=(vis+other-1.).abs()
        hidden=probs.masked_fill(~self.mask.isneginf(),0.).abs()
        direct=logits.softmax(-1)
        baseline=(probs-direct).abs()
        same=(goal[...,0]-goal.index_select(0,self.common)[...,0]).abs()
        out=probs@expanded_value.float()
        if self.certify and module.layer_idx in (0,self.depth-1):
            self.reference.append(reference64(logits,expanded_value,self.tags,self.source,probs,out,self.active))
        distance=(out-direct@expanded_value.float()).abs()
        diag=torch.stack((a.amax((1,2)),b.amax((1,2)),unity.amax((1,2)),
                          hidden.amax((1,2,3)),baseline.amax((1,2,3))*self.ordinary,
                          same.amax((1,2)),distance.amax((1,2,3))*self.ordinary),-1)
        # Conditional source probabilities from receiver logits even when vision has tiny mass.
        conditional=logits.masked_fill(~gate,-torch.inf).softmax(-1)
        p0=conditional.masked_fill(~first,0.).sum(-1)
        vals=torch.stack((base[...,0],vis,(vis-base[...,0]).abs(),p0),-1)
        self.step.append((diag,vals.mean((1,2)),vals[:,:,-1,:].mean(1)))
        return out.to(query.dtype).transpose(1,2).contiguous(),None
    def end(self):
        assert len(self.step)==self.depth
        err,mean,last=(torch.stack(t) for t in zip(*self.step,strict=True))
        self.history.append((err,mean.mean(0),last.mean(0),self.active))
        self.step=None
    def report(self):
        assert self.step is None and self.history
        err,mean,last,live=(torch.stack(t) for t in zip(*self.history,strict=True))
        # Every row has at least the initial suffix. Ignore later masked diagnostics on stopped rows.
        assert live[0].all() and not ((~live[:-1])&live[1:]).any()
        errors=err.masked_fill(~live[:,None,:,None],0.)
        checks=errors.amax((0,1,2))
        assert torch.isfinite(checks).all()
        a,b,c,d,e,f,g=checks.tolist()
        assert max(a,b,c)<5.e-6 and d==0.0 and max(e,f)<5.e-5,(a,b,c,d,e,f,g)
        decision=last.masked_fill(~live[...,None],0.)
        v=decision.sum(0)/live.sum(0)[:,None]
        assert torch.isfinite(v).all() and v.min()>=0 and v.max()<=1.00002
        # The last entry at time zero is the final prompt query. Subsequent entries give decode queries.
        cert=[]
        if self.certify:
            assert len(self.reference)==2*len(self.history)
            cert=torch.stack(self.reference).amax(0).tolist()
            assert cert[0]<5e-6 and cert[2]<5e-5,cert
        return dict(reference64=cert,max_error=checks.tolist(),calls=len(self.history)*self.depth,
                    steps=live.sum(0).tolist(),prefill=mean[0].tolist(),
                    last=last[0].tolist(),decision_mean=v.tolist(),
                    decision=decision.transpose(0,1).tolist(),
                    prefill_check=errors[0].amax(1).tolist(),
                    decode_check=(errors[1:].amax((0,2)) if len(errors)>1 else torch.zeros_like(errors[0,:,0])).tolist())

