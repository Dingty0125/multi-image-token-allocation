"""Controlled visual embeddings and pre-question KV transfers in original sequence order."""
from copy import copy
import torch
from retained_bank import Bank,fork
from cord_pack import bits
from tail_design import CAP,COMPACT,MODES,N,digest
from neighbor_reader import traced


def originals(base,choices):
    dev=base.vi.device
    rows=torch.tensor(choices,dtype=torch.long,device=dev)
    col=base.vi[rows]
    non=base.non[base.non<base.l]
    assert len(non)==18
    keep=torch.cat((col,non.expand(len(rows),-1)),1).sort(1).values
    assert (keep[:,1:]>keep[:,:-1]).all() and keep.max()<base.l
    return keep


class Embeddings:
    """Map visual features after compaction, without moving text or reassigning positions."""
    def __init__(self,base,physical):
        self.base=base
        self.choices=[z['keep'] for z in physical]
        ix=torch.tensor(self.choices,device=base.device)
        src=torch.tensor([z['values'] for z in physical],device=base.device)
        assert ix.shape==src.shape and base.N==2*base.M==2*N
        assert src.min()>=0 and src.max()<2*N and torch.equal(ix//N,src//N)
        self.changed=(src!=ix)
        self.features=base.values[src]
        assert base.values.dtype==torch.bfloat16
        self.locations=originals(base,self.choices)
        self.proof=None

    def __getattr__(self,k):
        return getattr(self.base,k)

    def sparse(self,choices):
        assert choices==self.choices
        x,p=self.base.sparse(choices)
        before=self.locations
        flags=self.base.ids[0,before]==self.base.eng.image_id
        length=flags.shape[1]
        assert torch.equal(p[:,:,:length],self.base.pos[:,0,before])
        assert torch.equal(x[:,:length],self.base.x[0,before])
        start=x[:,:length]
        observed=start[flags].reshape_as(self.features)
        assert torch.equal(observed[~self.changed],self.features[~self.changed])
        z=x.clone()
        dest=z[:,:length]
        dest[flags]=self.features.flatten(0,1)
        assert torch.equal(dest[flags],self.features.flatten(0,1))
        assert torch.equal(dest[~flags],start[~flags]) and torch.equal(z[:,length:],x[:,length:])
        if self.proof is None:
            self.proof=dict(counts=self.changed.sum(1).tolist(),pos=bits(p[:,:,:length]),
                            changed_sha=bits(self.features[self.changed]))
        return z,p


class Guard(Bank):
    """Inspect original positions at every step in addition to Bank's mask and cache checks."""
    def __init__(self,b,ids):
        self.prefix=originals(b,ids)
        self.prefill=b.pos[:,0,self.prefix]
        self.after=None
        super().__init__(b.eng,b,ids)
        assert self.cut==self.prefix.shape[1] and self.checks==self.depth
        assert torch.equal(self.p,self.prefill)
        assert torch.equal(self.tags<0,b.ids[0,self.prefix]!=self.eng.image_id)

    def call(self,mask,p,**kw):
        assert mask.dtype==torch.float32 and mask.shape[-2]==p.shape[-1]
        if self.after is None:
            assert torch.equal(p,self.prefill)
            expected=torch.ones((self.cut,self.cut),dtype=torch.bool,device=p.device).triu(1)
            assert torch.equal(mask.isneginf(),expected.expand_as(mask))
            assert not mask.masked_fill(expected,0.).count_nonzero()
            seen=set()
            def hook(layer,args,kwargs):
                assert kwargs['attention_mask'] is mask and id(layer) not in seen
                seen.add(id(layer))
            stack=self.eng.net.model.language_model.layers
            handles=[m.self_attn.register_forward_pre_hook(hook,with_kwargs=True) for m in stack]
            try:
                out=super().call(mask,p,**kw)
            finally:
                for h in handles:h.remove()
            self.checks=len(seen)
        else:
            n=self.step
            suffix=self.after if not n else self.after[:,:,-1:]+n
            length=self.cut+self.after.shape[-1]+n
            assert torch.equal(p,suffix.expand_as(p)) and mask.shape==(p.shape[1],1,p.shape[-1],length)
            assert kw['past_key_values'].get_seq_length()==length-p.shape[-1]
            out=super().call(mask,p,**kw)
            self.step+=1
        return out


def generate(bank,b,actions,access=None):
    assert bank.after is None and bank.live is None
    bank.after=b.pos[:,:,b.l:]
    bank.step=0
    logits=[]
    def run():
        ans,check,z=bank.run(b,actions,CAP,smoke=True,access=access)
        logits.append(z)
        return ans,check
    try:
        out=traced(b.eng,run)
        check=out['check']
        assert len(logits)==1 and check['steps']==bank.step
        assert check['verified']==2*bank.depth and check['hooks']==bank.step*bank.depth
    finally:
        bank.after=None
    return out,logits[0]


def tensors(bank):
    return [t for layer in bank.cache.layers for t in (layer.keys,layer.values)]


def require(tests):
    assert tests and torch.stack(tests).all().item()


def compact_positions(bank,idx,core,d):
    source=bank.prefix[idx].contiguous()
    target=core.prefix[d].expand(2,-1).contiguous()
    loc=torch.searchsorted(source,target)
    assert loc.max()<bank.cut and (loc[:,1:]>loc[:,:-1]).all()
    assert torch.equal(source.gather(1,loc),target)
    assert torch.equal(bank.tags[idx].gather(1,loc),core.tags[d].expand_as(loc))
    for i,v in enumerate(idx):
        assert torch.equal(bank.x[v].index_select(0,loc[i]),core.x[d])
        assert torch.equal(bank.p[:,v].index_select(1,loc[i]),core.p[:,d])
    return source,loc


def reduce_cache(bank,idx,core,d):
    """Retain already rotated keys and their original values, including all text columns."""
    assert d in MODES and len(idx)==2 and idx[0]!=idx[1]
    source,loc=compact_positions(bank,idx,core,d)
    before=int((source[0]!=source[1]).nonzero()[0,0])
    assert before>=15 and core.cut==18+5*(bank.cut-18)//8
    prefixes=torch.equal(bank.x[idx[0],:before],bank.x[idx[1],:before])
    assert prefixes and torch.equal(bank.p[:,idx[0],:before],bank.p[:,idx[1],:before])
    gather=[]
    ok=[]
    changes=[]
    similarity=[]
    leading=[]
    vis=core.tags[d]>=0
    for j,(z,ref) in enumerate(zip(tensors(bank),tensors(core),strict=True)):
        assert z.ndim==4 and z.shape[2]==bank.cut and z.dtype==ref.dtype==torch.bfloat16
        a,b=z[idx[0]],z[idx[1]]
        ok.append((a[:,:before]==b[:,:before]).all())
        parts=torch.stack([a.index_select(1,loc[0]),b.index_select(1,loc[1])])
        inds=loc[:,None,:,None].expand_as(parts)
        ok.append((parts==torch.gather(z[idx],2,inds)).all())
        assert parts.shape[2]==core.cut
        if j<2:
            # All of layer one's stored representations precede the first attention.
            ok.append((parts[0]==parts[1]).all())
            rows=torch.nn.functional.cosine_similarity(parts.float().flatten(1),ref[d].float().reshape(1,-1))
            similarity.append(rows)
        diff=(parts[0]!=parts[1]).any(dim=(0,2))
        changes.extend([(diff&vis).sum(),(diff&~vis).sum()])
        leading.append((parts[0,:,:before]!=ref[d,:,:before]).sum())
        gather.append(parts)
    require(ok)
    cos=torch.stack(similarity)
    assert torch.isfinite(cos).all() and cos.min().item()>.99
    assert len(gather)==2*bank.depth
    assert torch.equal(source[0,:before],core.prefix[d,:before])
    return gather,dict(columns=digest(loc.tolist()),before=before,checked=len(ok),
                       first=cos.tolist(),changed=torch.stack(changes).view(-1,2).tolist(),
                       before_physical=torch.stack(leading).tolist())


def graft(core,collected):
    """Exchange the origin of each disjoint block, keeping exactly the physical R positions."""
    assert len(core.choices)==len(collected)==2 and COMPACT==('UU','UV','VU','VV','F')
    assert all(len(t)==2*core.depth for t in collected)
    dev=core.x.device
    indices=torch.tensor([d for d in MODES for _ in COMPACT],device=dev)
    out=copy(core)
    out.choices=[core.choices[d] for d in MODES for _ in COMPACT]
    out.x=core.x.index_select(0,indices)
    out.p=core.p.index_select(1,indices)
    out.tags=core.tags.index_select(0,indices)
    out.prefix=core.prefix.index_select(0,indices)
    out.prefill=out.p
    out.cache=copy(core.cache)
    out.cache.layers=[copy(z) for z in core.cache.layers]
    ok=[]
    for j,initial in enumerate(tensors(core)):
        rows=[]
        for d in MODES:
            vis=core.tags[d]>=0
            a,b=collected[d][j]
            target=initial[d]
            assert a.shape==b.shape==target.shape and a.shape[1]==core.cut
            mask=vis[None,:,None]
            for tag in COMPACT:
                if tag=='F':
                    row=target
                else:
                    x,y=[a if t=='U' else b for t in tag]
                    row=torch.where(mask,x,y)
                    ok.append((row[:,vis]==x[:,vis]).all())
                    ok.append((row[:,~vis]==y[:,~vis]).all())
                    if tag[0]==tag[1]:ok.append((row==x).all())
                rows.append(row)
        z=torch.stack(rows)
        for i,ref in enumerate(rows):ok.append((z[i]==ref).all())
        layer=out.cache.layers[j//2]
        assert layer.__class__.__name__=='DynamicLayer'
        setattr(layer,('keys','values')[j%2],z)
    require(ok)
    out.persist=sum(z.numel()*z.element_size() for z in tensors(out))
    assert out.persist==5*core.persist and out.cache.get_seq_length()==core.cut
    return out,len(ok)


def reorder(src,order):
    idx=torch.tensor(order,dtype=torch.long,device=src.x.device)
    z=copy(src)
    z.x=src.x.index_select(0,idx)
    z.p=src.p.index_select(1,idx)
    z.tags=src.tags.index_select(0,idx)
    z.prefix=src.prefix.index_select(0,idx)
    z.prefill=z.p
    z.choices=[src.choices[i] for i in order]
    z.cache=fork(src.cache,idx)
    z.persist=sum(v.numel()*v.element_size() for v in tensors(z))
    return z
