"""Causal visual priors with independent switches for visual and nonvisual prefix queries."""
import math
import torch
from cord_pack import bits
from retained_bank import Bank,offsets
from neighbor_reader import traced
from operand_diagnostic import reduced
from photo_match_grid import (layers,cache_tensors,protected,bit_view,compare)
from prefix_role_design import (ROWS,COUNT,TWINS,LEFT,COPIES,DIAGONAL,WIDTH,LIMIT,
                                recipe,stopped,permutation)


def active(mode,visual):
    """One bit per prefix query. Visibility of individual keys is handled separately."""
    if mode=="P":return torch.ones_like(visual)
    if mode=="Q":return torch.zeros_like(visual)
    if mode=="V":return visual
    if mode=="D":return ~visual
    raise ValueError("unknown query treatment")


class Paired(Bank):
    def __init__(self,b,grid,smol,flip=False,audit=False,swap=0):
        assert not smol and b.M==384 and len(grid)==COUNT
        self.order=permutation(swap)
        assert not (flip and swap)
        if flip:self.order.reverse()
        self.inv=[self.order.index(i) for i in range(COUNT)]
        self.audit=audit
        self.trail=[]
        self.after=None
        self.calls=0
        physical=[grid[j] for j in self.order]
        device=b.ids.device
        ids=torch.tensor(physical,device=device)
        non=b.non[b.non<b.l]
        assert len(non)==18 and b.l==786
        keep=torch.cat((b.vi[ids],non.expand(COUNT,-1)),1).sort(1).values
        assert (keep[:,1:]>keep[:,:-1]).all() and keep.max()<b.l
        self.origin=keep
        self.expected=b.pos[:,0,keep]
        cfg=b.eng.net.config
        sep=[cfg.vision_end_token_id,cfg.vision_start_token_id,cfg.vision_end_token_id]
        names=["<|vision_end|>","<|vision_start|>","<|vision_end|>"]
        assert sep==b.eng.tokenizer.convert_tokens_to_ids(names)
        assert non.tolist()==list(range(15))+[399,400,785]
        assert b.ids[0,non[-3:]].tolist()==sep and b.ids[0,14].item()==sep[1]
        super().__init__(b.eng,b,physical,smol)
        assert self.cut==306 and torch.equal(self.p,self.expected)
        assert torch.equal(self.x,b.x[0,keep])
        assert torch.equal(self.tags<0,b.ids[0,keep]!=b.eng.image_id)
        tensors=cache_tensors(self.cache)
        assert len(tensors)==2*self.depth
        twins=[torch.tensor([self.inv[p[j]] for p in TWINS],device=device) for j in (0,1)]
        ok=[(bit_view(t).index_select(0,twins[0])==bit_view(t).index_select(0,twins[1])).all()
            for t in (self.x,self.tags,self.pre,*tensors)]
        ok.append((self.p[:,twins[0]]==self.p[:,twins[1]]).all())
        # Later visual states may change after an earlier separator received different offsets.
        # Compare only the prefix up to and including the first image's last retained site.
        for a,d,k in LEFT:
            start=15+k
            i,j=self.inv[a],self.inv[d]
            ok.append((self.pre[i,:start]==self.pre[j,:start]).all())
            for t in tensors:
                assert t.ndim==4 and t.shape[2]==self.cut
                ok.append((bit_view(t[i,:,:start,:])==bit_view(t[j,:,:start,:])).all())
        assert torch.stack(ok).all().item()
        self.details=dict(layers=self.depth,cut=self.cut,twins=len(TWINS),position=bits(self.p[:,self.inv]),
                          tags=bits(self.tags[self.inv]),prefix=bits(self.pre[self.inv]),suffix=bits(self.post[self.inv]),
                          cache_bytes=self.persist,changes=self.changes,markers=sep,early=len(LEFT))

    def prior(self,triangle):
        ix,columns,counts=offsets(self.tags,self.n,recipe(self.order),None)
        assert ix.tolist()==list(range(COUNT))
        expected=[];selectors=[];changes=[]
        for i,(j,t,c) in enumerate(zip(self.order,self.tags.tolist(),counts,strict=True)):
            mode,k,s=ROWS[j]
            assert c==[k,WIDTH-k] and t.count(-1)==self.cut-WIDTH
            expected.append([0. if x<0 else math.log(s/k) if x<self.n else
                             math.log((WIDTH-s)/(WIDTH-k)) for x in t])
            vis=self.tags[i]>=0
            selectors.append(active(mode,vis))
            if k==s and self.audit:
                for role in "PVDQ":
                    assert not torch.where(active(role,vis)[:,None],columns[i][None,:],0.).count_nonzero()
            visual=k!=s and mode in "PV"
            other=k!=s and mode in "PD"
            changes.append([288*visual,41616*visual,3*other,(2*k+288)*other])
        assert torch.equal(columns,torch.tensor(expected,dtype=torch.float32,device=columns.device))
        allowed=torch.stack(selectors)[:,:,None] & ~triangle[None]
        bias=torch.where(allowed,columns[:,None,:],0.).contiguous()
        altered=bias!=0
        vis=self.tags>=0
        def count(role):
            cells=altered & role[:,:,None]
            return [cells.any(2).sum(1),cells.sum((1,2))]
        seen=torch.stack(count(vis)+count(~vis),1)
        assert seen.tolist()==changes
        assert not (altered & (~vis)[:,None,:]).any()
        self.changes=seen[self.inv].tolist()
        return bias,columns

    def record(self,mask,p):
        if self.audit:
            self.trail.append(dict(before=mask.shape[-1]-p.shape[-1],width=p.shape[-1],
                                   mask=bits(mask[self.inv]),position=bits(p[:,self.inv])))

    def call(self,mask,p,**payload):
        assert mask.dtype==torch.float32 and not reduced()
        if self.after is None:
            assert self.calls==0 and p.shape==(3,COUNT,self.cut) and torch.equal(p,self.expected)
            assert mask.shape==(COUNT,1,self.cut,self.cut)
            triangle=torch.ones((self.cut,self.cut),dtype=torch.bool,device=p.device).triu(1)
            assert torch.equal(mask.isneginf(),triangle.expand_as(mask))
            assert not mask.masked_fill(triangle,0.).count_nonzero()
            self.pre,self.post=self.prior(triangle)
            actual=mask+self.pre[:,None]
            assert torch.equal(actual.isneginf(),mask.isneginf())
            assert torch.equal(actual[:,0].masked_fill(triangle,0.),self.pre)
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
        assert mask.shape==(COUNT,1,p.shape[-1],length)
        assert payload["past_key_values"].get_seq_length()==length-p.shape[-1]
        assert torch.equal(mask[:,:,0,:self.cut],self.post[:,None,:])
        assert not mask[:,:, -1,self.cut:].count_nonzero()
        self.record(mask,p)
        out=super().call(mask,p,**payload)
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
            answers,check,logits=self.run(b,recipe(self.order),limit,smoke=True)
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
        assert len(row["answers"])==len(logits)==COUNT
        for r in row["answers"]:
            if stress:
                assert self.step==r["generated"]==limit and r["capped"]
            else:
                cap,_,_=stopped(r["tokens"],r["gaps"],original,limit)
                assert bool(cap)==r["capped"]
        for j,k in COPIES:
            u,v=self.inv[j],self.inv[k]
            assert torch.equal(bit_view(logits[u]),bit_view(logits[v]))
            assert row["answers"][u]==row["answers"][v],j
        row["anchors"]=[bits(logits[self.inv[j]]) for j in DIAGONAL]
        return row,logits
