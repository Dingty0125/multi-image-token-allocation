"""Prefill each physical mask once, change only visual-key bias after the shared prefix.
The optional access rows select which stored visual keys the remaining queries can read.
"""
import math,copy,torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from coverage_reader import causal

def fork(cache,ix):
    z=copy.copy(cache)
    z.layers=[copy.copy(layer) for layer in cache.layers]
    for layer in z.layers:
        assert layer.__class__.__name__=='DynamicLayer'
        if layer.keys is None:
            assert layer.values is None
        else:
            layer.keys=layer.keys.index_select(0,ix)
            layer.values=layer.values.index_select(0,ix)
    return z

def sources(b,choices):
    x,p=b.sparse(choices)
    device=x.device;u=len(choices);k=len(choices[0])
    assert b.pages==2 and b.M*2==b.N
    assert all(len(row)==k for row in choices)
    assert 1<=k<=b.N
    cut=b.l-b.N+k
    tags=torch.full_like(b.ids[0],-1)
    tags[b.vi]=torch.arange(b.N,device=device)
    keep=b.vi[torch.tensor(choices,device=device)]
    orig=torch.cat((keep,b.non.expand(u,-1)),1).sort(dim=1).values
    assert torch.equal(orig[:,cut:],torch.arange(b.l,b.ids.shape[1],device=device).expand(u,-1))
    tags=tags[orig]
    assert torch.equal(tags[tags>=0].reshape(u,k),torch.tensor(choices,device=device))
    assert not (tags[:,cut:]>=0).any()
    assert torch.equal(x[:,cut:],x[:1,cut:].expand(u,-1,-1))
    assert torch.equal(p[:,:,cut:],p[:,:1,cut:].expand(-1,u,-1))
    return x,p,tags[:,:cut].contiguous(),cut

def offsets(tags,n,recipe,access):
    """Access is a set of original global indices per row. Text columns are untouched."""
    dev=tags.device
    ix=torch.tensor([row for row,_,_ in recipe],device=dev,dtype=torch.long)
    t=tags.index_select(0,ix)
    if access is not None:
        assert len(access)==len(recipe)
        # Avoid interpreting negative text indices as visual keys.
        valid=torch.zeros((len(recipe),2*n+1),device=dev,dtype=torch.bool)
        for j,ids in enumerate(access):
            assert 0<=min(ids)<=max(ids)<2*n and len(ids)==len(set(ids))
            valid[j,torch.tensor(ids,device=dev)]=True
        enabled=valid.gather(1,t+((t<0)*((2*n)+1)))
        assert list(map(len,access))==enabled.sum(1).tolist()
    else:enabled=(t>=0)
    a=enabled & (t<n);b=enabled & (t>=n)
    counts=torch.stack([a.sum(1),b.sum(1)],1).tolist()
    def value(amount,actual):
        assert math.isfinite(amount) and amount>=0 and (actual>0 or amount==0)
        return math.log(amount/actual) if amount else -math.inf
    shift=torch.tensor([[value(m,i),value(r,j),-math.inf,0.] for (_,m,r),(i,j) in zip(recipe,counts,strict=True)],device=dev,dtype=torch.float32)
    idx=torch.where(a,0,torch.where(b,1,torch.where(t<0,3,2)))
    bias=shift.gather(1,idx)
    assert not bias.isnan().any() and not bias[t<0].count_nonzero()
    assert all(sum(v[1:])>0 for v in recipe)
    expected=torch.tensor([[m,r] for (_,m,r) in recipe],device=dev,dtype=torch.float64)
    z=bias.double().exp()
    total=torch.stack([(z*a).sum(1),(z*b).sum(1)],1)
    assert (total-expected).abs().max()<.0005
    return ix,bias,counts

class Bank:
    def __init__(self,eng,b,choices,smol=False):
        self.eng=eng;self.smol=smol;self.n=b.M
        self.choices=choices
        self.depth=eng.net.config.text_config.num_hidden_layers
        assert eng.net.config.text_config._attn_implementation=='sdpa'
        x,p,tags,cut=sources(b,choices)
        self.x=x[:,:cut].contiguous().clone()
        self.p=p[:,:,:cut].contiguous().clone()
        self.cut=cut;self.tags=tags
        mask=causal(cut,0,x.device,torch.zeros((len(choices),cut),device=x.device,dtype=torch.float32))
        self.live=None
        with sdpa_kernel(SDPBackend.MATH):
            state=self.call(mask,self.p,inputs_embeds=self.x)
        self.cache=state.past_key_values
        assert self.cache.get_seq_length()==cut
        self.persist=sum(x.numel()*x.element_size() for l in self.cache.layers if l.keys is not None for x in (l.keys,l.values))
        assert self.persist>0
    def call(self,mask,p,**kw):
        if self.live is not None:self.live['mask']=mask
        if self.smol:
            assert torch.equal(p,p[:1].expand_as(p))
            p=p[0]
        return self.eng.net(**kw,attention_mask=mask if self.smol else {'full_attention':mask},
                            position_ids=p,use_cache=True,return_dict=True,logits_to_keep=1)
    def run(self,b,recipe,limit=24,smoke=False,reverse=False,access=None):
        with sdpa_kernel(SDPBackend.MATH):
            return self._decode(b,recipe,limit,smoke,reverse,access)
    def _decode(self,b,recipe,limit,smoke,reverse,access):
        assert 1<=limit<=32
        x,p,tags,cut=sources(b,self.choices)
        assert self.cut==cut and self.n==b.M and torch.equal(tags,self.tags)
        assert torch.equal(x[:,:cut],self.x) and torch.equal(p[:,:,:cut],self.p)
        width=len(recipe);seq=x.shape[1];dev=x.device
        if reverse:
            recipe=recipe[::-1]
            if access is not None:access=access[::-1]
        ix,prior,counts=offsets(tags,self.n,recipe,access)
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
            for j,((row,l,r),(v,w)) in enumerate(zip(recipe,counts,strict=True)):
                active=set(self.choices[row] if access is None else access[j])
                def elem(z):
                    if z<0:return 0.
                    if z not in active:return -math.inf
                    m,n=(l,v) if z<self.n else (r,w)
                    return math.log(m/n) if m else -math.inf
                target=torch.tensor([elem(t) for t in tags[row].tolist()],device=dev,dtype=prior.dtype)
                assert torch.equal(target,prior[j])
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

def run_verified(bank,b,recipe,limit,smoke,conflict,access=None):
    y,c,z=bank.run(b,recipe,limit,smoke,False,access)
    if smoke:
        a,s,q=bank.run(b,recipe,limit,smoke,True,access)
        if y!=a or c!=s or not torch.equal(z,q):
            conflict(dict(check='permutation',left=y,right=a,stat=c,reverse=s,max_abs=float((z-q).abs().max())))
            raise ValueError('batch permutation disagrees')
    return y,c,z
