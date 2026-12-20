"""Fork a common Qwen visual prefix into genuinely independent question suffixes."""
import copy
import torch
from cord_pack import bits,encode
from mp_design import H,W,PROMPT,ranking
from query_page import view

BYTES=36864   # 36 layers times K and V times 256 scalars times two bytes


def payload(cache,rows,n):
    assert len(cache.layers)==36 and cache.get_seq_length()==n
    tensors=[]
    for layer in cache.layers:
        assert type(layer).__name__=='DynamicLayer'
        for v in (layer.keys,layer.values):
            assert v.ndim==4 and v.shape[0]==rows and v.shape[2]==n
            assert v.dtype==torch.bfloat16 and v.shape[1]*v.shape[-1]==256
            tensors.append(v)
    assert sum(v.numel()*v.element_size() for v in tensors)==rows*n*BYTES
    return tensors


def signature(cache,rows,n):
    tensors=payload(cache,rows,n)
    a=torch.stack(tensors)
    assert torch.isfinite(a).all()
    return bits(a)


class Prefix:
    def __init__(self,e,x,pos,selector=False,inspect=True):
        self.e=e
        self.rows,self.n=x.shape[:2]
        self.inspect=inspect
        assert pos.shape==(3,self.rows,self.n) and self.rows==(2 if selector else 1)
        # Take contiguous copies, independent even of the first query's storage.
        x=x.contiguous().clone()
        pos=pos.contiguous().clone()
        logits,self.cache,self.last=e.prefill((x,pos))
        self.last=self.last.clone()
        self.first=logits.clone() if selector else None
        self.size=self.rows*self.n*BYTES
        self.extra=0 if not selector else self.first.numel()*self.first.element_size()
        if inspect:
            assert torch.isfinite(logits).all()
            self.audit=dict(cut=self.n,rows=self.rows,kv_bytes=self.size,logit_bytes=self.extra,
                            pos=bits(pos),hidden=bits(x),layers=36,first=bits(logits),
                            frozen=signature(self.cache,self.rows,self.n))

    def fork(self):
        c=copy.copy(self.cache)
        c.layers=[]
        for source in self.cache.layers:
            layer=copy.copy(source)
            layer.keys=source.keys.clone()
            layer.values=source.values.clone()
            c.layers.append(layer)
        if self.inspect:
            original=payload(self.cache,self.rows,self.n)
            current=payload(c,self.rows,self.n)
            assert all(x.data_ptr()!=y.data_ptr() for x,y in zip(original,current,strict=True))
        return c

    def check(self,x,pos):
        assert self.inspect and self.first is None
        assert bits(x[:,:self.n])==self.audit['hidden']
        assert bits(pos[:,:,:self.n])==self.audit['pos']
        assert self.n<x.shape[1] and torch.equal(self.last,pos[:,:,self.n-1:self.n])

    def finish(self):
        assert signature(self.cache,self.rows,self.n)==self.audit['frozen']
        if self.first is not None:assert bits(self.first)==self.audit['first']
        return self.audit


def scorer(e,values,bank,inspect=True):
    assert len(bank)==2 and all(len(t)==96 for t in bank)
    x,p=e.pack(e.text(PROMPT),[view(values,k,H,W) for k in bank])
    return Prefix(e,x,p,True,inspect)


def ask(e,pool,text,dev=False):
    ids=encode(e,text)
    assert 0<len(ids)<=512 and e.image_id not in ids and pool.first is not None
    q=e.template(PROMPT)
    assert encode(e,q+text)==encode(e,q)+ids
    target=torch.tensor(ids,dtype=torch.long,device=e.device)
    embeds=e.net.get_input_embeddings()(target)[None].expand(2,-1,-1)
    n=target.numel()
    p=pool.last+torch.arange(1,n+1,device=e.device)[None,None,:]
    state=pool.fork()
    y=e.net(inputs_embeds=embeds,position_ids=p,past_key_values=state,
            use_cache=True,return_dict=True,logits_to_keep=n)
    assert y.past_key_values.get_seq_length()==pool.n+n
    z=torch.cat((pool.first[:,None],y.logits[:,:-1]),1).float()
    assert z.shape[:2]==(2,n) and torch.isfinite(z).all()
    logp=z.log_softmax(2).gather(-1,target.expand(2,-1)[:,:,None])[:,:,0]
    values=logp.mean(1).tolist()
    info=dict(steps=n,scores=values,rank=ranking(values),logp=logp.tolist())
    if dev:
        alt=z[:,torch.arange(n,device=e.device),target]-z.logsumexp(-1)
        err=float((alt-logp).abs().max())
        assert err<.0001
        info.update(recomputed=err)
    return info


def suffix(e,pool,x,pos):
    n=pool.n
    assert pool.first is None
    return continuation(e,pool,x[:,n:],pos[:,:,n:])


def continuation(e,pool,x,pos):
    assert pool.first is None and x.shape[1]==pos.shape[2] and x.shape[1]>0
    state=pool.fork()
    y=e.net(inputs_embeds=x,position_ids=pos,past_key_values=state,
            use_cache=True,return_dict=True,logits_to_keep=1)
    assert y.past_key_values.get_seq_length()==x.shape[1]+pool.n
    return y.logits[:,-1],y.past_key_values,pos[:,:,-1:]


def cached_answer(e,pool,packed):
    x,pos=packed
    pool.check(x,pos)
    steps=[]
    def before(module,args,k):
        i=len(steps)
        assert not args and k['use_cache']
        if i:
            assert k.get('inputs_embeds') is None and k['input_ids'].shape==(1,1)
            assert k['past_key_values'].get_seq_length()==x.shape[1]+i-1
            expected=pos[:,:,-1:]+i
        else:
            assert k['past_key_values'].get_seq_length()==pool.n
            assert k['past_key_values'] is not pool.cache and k.get('input_ids') is None
            assert torch.equal(k['inputs_embeds'],x[:,pool.n:])
            expected=pos[:,:,pool.n:]
        assert torch.equal(k['position_ids'],expected)

    def after(module,args,out):
        z=out.logits[:,-1].float()
        assert z.ndim==2 and z.shape[0]==1
        val,top=z[0].topk(2)
        steps.append((val[0]-val[1],top,torch.isfinite(z).all()))

    observers=[e.net.register_forward_pre_hook(before,with_kwargs=True),e.net.register_forward_hook(after)]
    try:
        pf=suffix(e,pool,x,pos)
        tokens=e.decode(pf,32)
    finally:
        for hook in observers:hook.remove()
    assert pf[1].get_seq_length()==x.shape[1]+len(steps)-1
    r,=e.unpack(tokens)
    assert 1<=len(steps)==r['generated']==tokens.shape[1]<=32
    gap,top,good=(torch.stack(t) for t in zip(*steps,strict=True))
    assert good.all() and torch.isfinite(gap).all() and (gap>=0.).all()
    assert torch.all((tokens[0]==top[:,0])|(gap==0.))
    r.update(tokens=tokens[0].tolist(),gaps=gap.tolist(),top=top.tolist(),margin=float(gap[0]))
    assert not set(r['tokens'][:-1]).intersection(e.eos)
    assert r['capped']==(r['tokens'][-1] not in e.eos)
    assert not r['capped'] or len(steps)==32
    return r,pf[0].float()

