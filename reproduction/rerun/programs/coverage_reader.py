"""A fixed image prefix that can answer different requests with different column weights."""
import torch,copy,math
from coverage_design import table,scale,targets
from torch.nn.attention import SDPBackend,sdpa_kernel

def fork_cache(src,n):
    # Version-locked transformers DynamicLayer.update replaces tensor fields using torch.cat.
    # The new layer containers share the immutable prefix up to their first update.
    assert n>=1
    dup=copy.copy(src)
    dup.layers=[copy.copy(v) for v in src.layers]
    for v in dup.layers:
        assert v.__class__.__name__=='DynamicLayer'
        if v.keys is None:
            assert v.values is None
            continue
        assert v.keys.shape==v.values.shape and v.keys.shape[0]==1
        v.keys=v.keys.expand(n,-1,-1,-1)
        v.values=v.values.expand(n,-1,-1,-1)
    return dup

def check_cache(src,dup,cut,depth):
    diff=[]
    assert src.get_seq_length()==cut and dup.get_seq_length()>=cut
    for u,v in zip(src.layers,dup.layers,strict=True):
        if u.keys is None:
            assert v.keys is None and u.values is None and v.values is None
            continue
        for p,q in ((u.keys,v.keys),(u.values,v.values)):
            assert p.shape[2]==cut and q.shape[2]>=cut
            diff.append((p==q[:,:,:cut,:]).all())
    assert len(diff)==2*depth and torch.stack(diff).all().item()
    return len(diff)

def causal(seq,begin,device,bias):
    m=bias[:,None,None,:].expand(-1,1,seq-begin,-1).clone()
    q=torch.arange(begin,seq,device=device)
    k=torch.arange(seq,device=device)
    return m.masked_fill_(k[None,:]>q[:,None],-torch.inf)

def input_parts(b,ids):
    x,pos=b.sparse([ids]);dev=x.device
    cut=b.l-b.N+len(ids)
    keep=torch.tensor(ids,device=dev)
    orig=torch.cat((b.vi[keep],b.non)).sort().values
    labels=torch.full_like(b.ids[0],2)
    labels[b.vi]=torch.arange(b.N,device=dev)//b.M
    tags=labels[orig]
    assert torch.equal(orig[cut:],torch.arange(b.l,b.ids.shape[1],device=dev))
    assert (tags[cut:]==2).all() and cut==15+2*(b.pages-1)+1+len(ids)
    return x,pos,tags,cut

class Static:
    def __init__(self,eng,b,ids):
        assert b.pages==2 and b.N==b.M*2
        self.eng=eng;self.ids=ids;self.n=b.M
        self.depth=eng.net.config.text_config.num_hidden_layers
        assert eng.net.config.text_config._attn_implementation=='sdpa'
        x,pos,tags,cut=input_parts(b,ids)
        self.cut=cut
        self.x=x[:,:cut].contiguous().clone();self.pos=pos[:,:,:cut].contiguous().clone()
        self.tags=tags[:cut].clone()
        assert (self.tags==0).sum()==(self.tags==1).sum()==len(ids)//2
        mask=causal(cut,0,x.device,torch.zeros((1,cut),device=x.device,dtype=torch.float32))
        with sdpa_kernel(SDPBackend.MATH):
            ans=eng.net(inputs_embeds=self.x,position_ids=self.pos,attention_mask={'full_attention':mask},
                        use_cache=True,return_dict=True,logits_to_keep=1)
        self.cache=ans.past_key_values
        assert self.cache.get_seq_length()==cut
        self.persist=sum(a.numel()*a.element_size() for layer in self.cache.layers if layer.keys is not None for a in (layer.keys,layer.values))
        assert self.persist>0

    def decode(self,b,k,reverse=False,smoke=False,limit=24):
        with sdpa_kernel(SDPBackend.MATH):
            return self._decode(b,k,reverse,smoke,limit)

    def _decode(self,b,k,reverse,smoke,limit):
        eng=self.eng
        x,p,tags,cut=input_parts(b,self.ids)
        assert self.cut==cut and torch.equal(self.x,x[:,:cut]) and torch.equal(self.pos,p[:,:,:cut])
        assert torch.equal(self.tags,tags[:cut])
        grid=table(b.M,k)
        if reverse:grid=grid[::-1]
        width=len(grid)
        length=x.shape[1];dev=x.device
        assert b.M==self.n and len(self.ids) in (2*self.n,k)
        shifts=torch.tensor([(*scale(b.M,k,len(self.ids)//2,u,j),0.) for u,j in grid],
                            dtype=torch.float32,device=dev)
        bias=shifts[:,tags]
        mask=causal(length,cut,dev,bias)
        # Both exactly zero source probabilities and ordinary nonzero rows are tested.
        assert not bias.isnan().any() and (bias[:,tags==2]==0).all()
        if smoke:
            keep=torch.tensor([u for u,j in grid],device=dev)
            assert (bias[:,tags!=2].double().exp().sum(1)-keep).abs().max()<0.0001
            assert torch.equal(mask[:,:,-1,:],bias[:,None,:])
            assert torch.equal(mask[...,-1,:],mask[...,0,:].masked_fill(
                    torch.arange(length,device=dev)[None,None,:]>cut,0))
            for i,(u,j) in enumerate(grid):
                assert abs(float(bias[i,tags==0].double().exp().sum())-u*targets(j,k)/k)<.0001
                assert abs(float(bias[i,tags==1].double().exp().sum())-u*(1-targets(j,k)/k))<.0001
                assert torch.isneginf(mask[i,0,:,cut:]).equal(torch.ones((length-cut,length-cut),device=dev,dtype=torch.bool).triu(1))
        fresh=fork_cache(self.cache,width)
        assert fresh.get_seq_length()==cut
        record={'hits':0}
        def intercept(mod,args,kw):
            assert kw['attention_mask'] is record['current']
            record['hits']+=1
        hooks=[q.self_attn.register_forward_pre_hook(intercept,with_kwargs=True) for q in eng.net.model.language_model.layers] if smoke else []
        def forward(m,**kw):
            if smoke:record['current']=m
            return eng.net(attention_mask={'full_attention':m},use_cache=True,return_dict=True,logits_to_keep=1,**kw)
        try:
            out=forward(mask,inputs_embeds=x[:,cut:].expand(width,-1,-1).contiguous(),
                        position_ids=p[:,:,cut:].expand(-1,width,-1).contiguous(),past_key_values=fresh)
            assert out.past_key_values.get_seq_length()==length
            pairs=check_cache(self.cache,out.past_key_values,cut,self.depth)
            scores=out.logits[:,-1].float()
            assert torch.isfinite(scores).all()
            best=scores.topk(2,dim=-1).values
            margins=(best[:,0]-best[:,1]).tolist()
            last=p[:,:,-1:].expand(-1,width,-1)
            finished=torch.zeros(width,dtype=torch.bool,device=dev)
            ids=[]
            for j in range(limit):
                assert out.past_key_values.get_seq_length()==length+j
                y=out.logits[:,-1].argmax(-1,keepdim=True)
                ids.append(y)
                for stop in eng.eos:finished|=y[:,0]==stop
                if j+1==limit or finished.all().item():break
                cur=torch.nn.functional.pad(bias,(0,j+1))[:,None,None,:].contiguous()
                if smoke:assert torch.equal(cur[:,0,0,:length],bias) and not cur[...,length:].count_nonzero()
                out=forward(cur,input_ids=y,past_key_values=out.past_key_values,position_ids=last+j+1)
        finally:
            for h in hooks:h.remove()
        assert self.cache.get_seq_length()==cut
        if smoke:assert record['hits']==self.depth*len(ids)
        y=eng.unpack(torch.cat(ids,1))
        for v,m in zip(y,margins,strict=True):v.update(margin=m)
        stats=dict(layers=self.depth,pairs=pairs,seq=length,cut=cut,steps=len(ids),hooks=record['hits'])
        if reverse:return y[::-1],stats,scores.flip(0)
        return y,stats,scores
