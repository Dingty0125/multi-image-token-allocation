"""Per-key log weights applied to an unaltered sparse prefix. Decode mirrors retained_bank.Bank."""
from retained_bank import Bank,sources,fork,causal,run_verified
from correction_design import weights,metadata,fixed,LABELS
import math,torch

def link(features,n,ids,smoke):
    assert features.shape[0]==2*n and features.ndim==2
    x=torch.nn.functional.normalize(features.float(),dim=-1)
    assert torch.isfinite(x).all() and not torch.backends.cuda.matmul.allow_tf32
    gone=sorted(set(range(2*n))-set(ids))
    held=torch.tensor(ids,device=x.device)
    source=torch.tensor(gone,device=x.device)
    sim=x[source]@x[held].T
    same=(source//n)[:,None]==(held//n)[None,:]
    trace={}
    for tag,table in [('S',sim),('L',sim.masked_fill(~same,-math.inf))]:
        val,j=table.max(1)
        if smoke:
            # Independent linear scan over columns including deterministic tie order.
            cpu=table.cpu().numpy()
            import numpy as np
            assert np.array_equal(cpu.argmax(axis=1),j.cpu().numpy())
            approx=(x[source].double()*x[held[j]].double()).sum(1)
            assert (approx-val).abs().max()<2.e-5
        trace[tag]=list(map(list,zip(j.tolist(),val.tolist(),strict=True)))
    profiles=weights(n,ids,trace)
    return profiles,trace,metadata(n,ids,profiles,trace)

def bias_table(tags,n,recipe,access):
    assert access is None and tags.shape[0]==1
    index=torch.zeros(len(recipe),device=tags.device,dtype=torch.long)
    result=torch.zeros(len(recipe),tags.shape[1],device=tags.device,dtype=torch.float32)
    keep=tags[0]>=0
    assert all(row==0 for row,_,_ in recipe)
    logs=[[math.log(v) for v in shape] for _,shape,label in recipe]
    result[:,keep]=torch.tensor(logs,device=tags.device,dtype=torch.float32)
    assert not result[:,~keep].count_nonzero() and result.isfinite().all()
    cells=fixed(n,tags[0][keep].tolist())
    return index,result,[cells]*len(recipe)

class Shaped(Bank):
    def _decode(self,b,recipe,limit,smoke,reverse,access):
        assert 1<=limit<=32
        x,p,tags,cut=sources(b,self.choices)
        assert self.cut==cut and self.n==b.M and torch.equal(tags,self.tags)
        assert torch.equal(x[:,:cut],self.x) and torch.equal(p[:,:,:cut],self.p)
        width=len(recipe);seq=x.shape[1];dev=x.device
        if reverse:
            recipe=recipe[::-1]
            if access is not None:access=access[::-1]
        ix,prior,counts=bias_table(tags,self.n,recipe,access)
        bias=torch.nn.functional.pad(prior,(0,seq-cut))
        mask=causal(seq,cut,dev,bias)
        cache=fork(self.cache,ix)
        assert cache.get_seq_length()==cut
        hooks=[]
        if smoke:
            key=torch.arange(seq,device=dev)[None,:]
            q=torch.arange(cut,seq,device=dev)[:,None]
            assert torch.equal(mask[:,0].isneginf(),(key>q)[None]|bias.isneginf()[:,None])
            assert torch.equal(mask[:,:,0,:cut],prior[:,None]) and torch.equal(mask[:,0,-1],bias)
            # Independently reconstruct the entire column bias vector from physical original indices.
            for j,(row,shape,label) in enumerate(recipe):
                physical=list(self.choices[row])
                target={position:math.log(v) for position,v in zip(physical,shape,strict=True)}
                prior2=[target.get(t,0.) for t in tags[row].tolist()]
                assert torch.equal(prior[j],torch.tensor(prior2,device=dev,dtype=prior.dtype))
            self.live={'hits':0}
            def check(m,a,k):
                assert self.live['mask'] is k['attention_mask']
                self.live['hits']+=1
            lm=self.eng.net.model
            layers=(lm.text_model if self.smol else lm.language_model).layers
            assert len(layers)==self.depth
            hooks=[v.self_attn.register_forward_pre_hook(check,with_kwargs=True) for v in layers]
        try:
            pos=p[:,:1,cut:].expand(-1,width,-1).contiguous()
            out=self.call(mask,pos,inputs_embeds=x[:1,cut:].expand(width,-1,-1).contiguous(),past_key_values=cache)
            logits=out.logits[:,-1].float()
            assert torch.isfinite(logits).all()
            scores=logits.topk(2,-1).values
            margin=(scores[:,0]-scores[:,1]).tolist()
            done=torch.zeros(width,device=dev,dtype=torch.bool);tokens=[]
            for j in range(limit):
                assert out.past_key_values.get_seq_length()==seq+j
                y=out.logits[:,-1].argmax(-1,keepdim=True)
                tokens.append(y)
                for eos in self.eng.eos:done|=y[:,0]==eos
                if j+1==limit or done.all().item():break
                step=torch.nn.functional.pad(bias,(0,j+1))[:,None,None,:].contiguous()
                if smoke:assert torch.equal(step[:,0,0,:seq],bias) and not step[:,:,:,seq:].count_nonzero()
                out=self.call(step,pos[:,:,-1:]+j+1,input_ids=y,past_key_values=out.past_key_values)
        finally:
            for h in hooks:h.remove()
            live=self.live;self.live=None
        assert self.cache.get_seq_length()==cut
        checks=[]
        for base,updated in zip(self.cache.layers,out.past_key_values.layers,strict=True):
            if base.keys is None:
                assert updated.keys is None
                continue
            for initial,last in ((base.keys,updated.keys),(base.values,updated.values)):
                assert initial.shape[2]==cut
                checks.append((initial.index_select(0,ix)==last[:,:,:cut]).all())
        assert len(checks)==2*self.depth and torch.stack(checks).all().item()
        hits=live['hits'] if smoke else 0
        if smoke:assert hits==self.depth*len(tokens)
        ans=self.eng.unpack(torch.cat(tokens,dim=1))
        assert max(a['generated'] for a in ans)==len(tokens)
        for a,m in zip(ans,margin,strict=True):a.update(margin=m)
        info=dict(layers=self.depth,verified=len(checks),cut=cut,seq=seq,hooks=hits,steps=len(tokens),
                  active=counts[::-1] if reverse else counts)
        return (ans[::-1],info,logits.flip(0)) if reverse else (ans,info,logits)
