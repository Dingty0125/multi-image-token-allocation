"""Check full-grid positions, sparse prefixes and masked suffixes on both readers."""
from contextlib import contextmanager
import math
import torch
from cord_pack import bits
from retained_bank import Bank,offsets
from neighbor_reader import traced
from operand_diagnostic import reduced,reduction
from decomposed_page_design import ROWS,TWINS,DIAGONAL,WIDTH,LIMIT,recipe,stopped


def layers(e,smol):
    main=e.net.model
    return (main.text_model if smol else main.language_model).layers


def cache_tensors(cache):
    return [x for layer in cache.layers for x in (layer.keys,layer.values)]


@contextmanager
def protected(e,advise):
    assert reduced() is True and not torch.backends.cuda.matmul.allow_tf32
    def verify(net,args):
        assert not reduced() and not torch.backends.cuda.matmul.allow_tf32
        advise[0]+=1
    with reduction(False):
        h=e.net.register_forward_pre_hook(verify)
        try:yield
        finally:h.remove()
    assert reduced() is True


def bit_view(x):
    # Reinterpret equal-width scalars. Equality of floats alone equates +0 and -0.
    if x.dtype==torch.bfloat16:return x.view(torch.int16)
    if x.dtype==torch.float32:return x.view(torch.int32)
    assert x.dtype==torch.int64
    return x


def compare(a,b,flip=False):
    assert len(a)==len(b)>0
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        if flip:y=y.flip(0)
        assert x.shape==y.shape and x.dtype==y.dtype
        if not torch.equal(bit_view(x),bit_view(y)):
            raise AssertionError(("tensor",i,(x.float()-y.float()).abs().max().item()))
    return len(a)


class Paired(Bank):
    def __init__(self,b,grid,smol,flip=False,audit=False):
        assert b.M==(405 if smol else 768) and len(grid)==18
        self.order=list(range(18))[::(-1 if flip else 1)]
        self.inv=[self.order.index(i) for i in range(18)]
        self.audit=audit
        self.trail=[]
        self.after=None
        self.calls=0
        physical=[grid[j] for j in self.order]
        device=b.ids.device
        ids=torch.tensor(physical,device=device)
        non=b.non[b.non<b.l]
        assert len(non)==(29 if smol else 18)
        keep=torch.cat((b.vi[ids],non.expand(18,-1)),1).sort(1).values
        assert (keep[:,1:]>keep[:,:-1]).all() and keep.max()<b.l
        self.origin=keep
        self.expected=b.pos[:,0,keep]
        super().__init__(b.eng,b,physical,smol)
        assert self.cut==len(non)+WIDTH and torch.equal(self.p,self.expected)
        assert torch.equal(bit_view(self.x),bit_view(b.x[0,keep]))
        assert torch.equal(keep[self.tags<0].reshape(18,-1),non.expand(18,-1))
        assert torch.equal(self.tags<0,b.ids[0,keep]!=b.eng.image_id)
        assert len(cache_tensors(self.cache))==2*self.depth
        twins=[torch.tensor([self.inv[p[j]] for p in TWINS],device=device) for j in (0,1)]
        ok=[(bit_view(t).index_select(0,twins[0])==bit_view(t).index_select(0,twins[1])).all()
            for t in (self.x,self.tags,self.pre,*cache_tensors(self.cache))]
        ok.append((self.p[:,twins[0]]==self.p[:,twins[1]]).all())
        assert torch.stack(ok).all().item()
        self.details=dict(layers=self.depth,cut=self.cut,twins=len(TWINS),position=bits(self.p),
                          tags=bits(self.tags),prefix=bits(self.pre),suffix=bits(self.post),
                          cache_bytes=self.persist)

    def columns(self,pre):
        actions=recipe(self.order,pre)
        ix,base,counts=offsets(self.tags,self.n,actions,None)
        assert ix.tolist()==list(range(18))
        expected=[]
        for j,t,c in zip(self.order,self.tags.tolist(),counts,strict=True):
            k,h,s,z=ROWS[j]
            assert c==[k,WIDTH-k] and t.count(-1)==self.cut-WIDTH
            w,r=(h,WIDTH-h) if pre else (s,z)
            def column(tag):
                if tag<0:return 0.
                amount,count=(w,k) if tag<self.n else (r,WIDTH-k)
                assert count>0
                return math.log(amount/count) if amount else -math.inf
            vec=[column(x) for x in t]
            if k in (0,WIDTH):assert k==h==s and not any(vec)
            masked=(k if w==0 else 0)+(WIDTH-k if r==0 else 0)
            assert vec.count(-math.inf)==masked
            expected.append(vec)
        assert torch.equal(base,torch.tensor(expected,dtype=torch.float32,device=base.device))
        return base

    def record(self,mask,p):
        if self.audit:
            self.trail.append(dict(before=mask.shape[-1]-p.shape[-1],width=p.shape[-1],
                                   mask=bits(mask[self.inv]),position=bits(p[:,self.inv])))

    def call(self,mask,p,**payload):
        assert mask.dtype==torch.float32 and not reduced()
        if self.after is None:
            assert self.calls==0 and p.shape==(3,18,self.cut) and torch.equal(p,self.expected)
            self.pre,self.post=self.columns(True),self.columns(False)
            assert mask.shape==(18,1,self.cut,self.cut)
            triangle=torch.ones((self.cut,self.cut),dtype=torch.bool,device=p.device).triu(1)
            assert torch.equal(mask.isneginf(),triangle.expand_as(mask))
            assert not mask.masked_fill(triangle,0.).count_nonzero()
            actual=mask+self.pre[:,None,None,:]
            assert torch.isfinite(self.pre).all()
            target=self.pre[:,None,None,:].expand_as(mask).masked_fill(triangle,-torch.inf)
            assert torch.equal(actual,target)
            self.record(actual,p)
            seen=set()
            def check(layer,args,kwargs):
                assert kwargs["attention_mask"] is actual and id(layer) not in seen
                seen.add(id(layer))
            hooks=[m.self_attn.register_forward_pre_hook(check,with_kwargs=True) for m in layers(self.eng,self.smol)]
            try:result=super().call(actual,p,**payload)
            finally:
                for h in hooks:h.remove()
            assert len(seen)==self.depth
            self.calls+=1
            return result
        j=self.step
        expect=self.after if j==0 else self.after[:,:,-1:]+j
        assert torch.equal(p,expect.expand_as(p))
        length=self.cut+self.after.shape[-1]+j
        assert mask.shape==(18,1,p.shape[-1],length)
        assert payload["past_key_values"].get_seq_length()==length-p.shape[-1]
        # Check every query including the first text token and every decoding step.
        bias=torch.nn.functional.pad(self.post,(0,length-self.cut))
        expected=bias[:,None,None,:].expand_as(mask)
        if j==0:
            q=torch.arange(self.cut,length,device=p.device)
            k=torch.arange(length,device=p.device)
            expected=expected.masked_fill(k[None,:]>q[:,None],-torch.inf)
        assert torch.equal(mask,expected)
        self.record(mask,p)
        out=super().call(mask,p,**payload)
        assert torch.isfinite(out.logits[:,-1]).all()
        self.step+=1
        self.calls+=1
        return out

    def read(self,b,limit=LIMIT,stress=False):
        assert self.after is self.live is None
        self.trail=self.trail[:1]
        self.after=b.pos[:,:,b.l:]
        self.step=0
        scores=[]
        def work():
            answers,check,logits=self.run(b,recipe(self.order,False),limit,smoke=True)
            scores.append(logits)
            return answers,check
        original=self.eng.eos
        if stress:self.eng.eos=[]
        try:row=traced(self.eng,work)
        finally:
            self.eng.eos=original
            self.after=None
        check=row["check"]
        assert self.step==check["steps"] and check["verified"]==2*self.depth
        assert len(scores)==1 and self.step*self.depth==check["hooks"]
        logits=scores[0]
        assert len(row["answers"])==len(logits)==18
        for r in row["answers"]:
            if stress:
                assert self.step==r["generated"]==limit and r["capped"]
            else:
                cap,_,_=stopped(r["tokens"],r["gaps"],original,limit)
                assert bool(cap)==r["capped"]
        for j in DIAGONAL:
            u,v=self.inv[j],self.inv[9+j]
            assert torch.equal(bit_view(logits[u]),bit_view(logits[v]))
            assert row["answers"][u]==row["answers"][v],j
        assert torch.isfinite(logits).all()
        assert torch.isfinite(torch.tensor([x for ans in row["answers"] for x in ans["gaps"]])).all()
        row["anchors"]=[bits(logits[self.inv[j]]) for j in DIAGONAL]
        row["initial"]=[bits(logits[self.inv[j]]) for j in range(18)]
        return row,logits
