"""Paired 18-row split allocation with independent prefix and suffix weights."""
from contextlib import contextmanager
import factor_journal as evidence
import math
import torch
from cord_pack import bits
from retained_bank import Bank,offsets,sources,causal,fork
from neighbor_reader import traced
from operand_diagnostic import reduced,reduction
from ordinary_suffix_design import ROWS,TWINS,DIAGONAL,WIDTH,LIMIT,recipe,stopped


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
    assert x.dtype in (torch.int64,torch.bool,torch.int32)
    return x


def safe_number(v):
    n=float(v)
    if math.isfinite(n):return n
    return "NaN" if math.isnan(n) else ("+Inf" if n>0 else "-Inf")


def locate(bad,order,axis):
    count=int(bad.sum().item())
    if not count:return {}
    flat=int(bad.flatten().int().argmax().item())
    index=[int(v) for v in torch.unravel_index(torch.tensor(flat),bad.shape)]
    info=dict(count=count,flat=flat,index=index)
    if axis is not None and order is not None and bad.shape[axis]==len(order):
        info.update(physical_row=index[axis],canonical_row=order[index[axis]])
    return info


def tensor_issue(where,x,y,order=None,axis=0,**detail):
    # x is expected, y is observed. Include signed-zero and NaN payloads in
    # the digests, and make the first difference readable without the tensors.
    info=dict(xshape=list(x.shape),yshape=list(y.shape),xdtype=str(x.dtype),ydtype=str(y.dtype),
              first=bits(x),second=bits(y))
    if x.shape==y.shape and x.dtype==y.dtype:
        bad=bit_view(x)!=bit_view(y)
        info.update(locate(bad,order,axis))
        if "flat" in info:
            if "observed_order" in detail:
                row=info.pop("physical_row")
                info.update(reference_physical_row=row,observed_physical_row=detail["observed_order"].index(row))
            info.update(values=[safe_number(z.flatten()[info["flat"]]) for z in (x,y)],
                        max_abs=safe_number((x.float()-y.float()).abs().nan_to_num().max()))
    evidence.reject(where,**info,**detail)


def finite(where,x,order,step,context):
    bad=~torch.isfinite(x)
    if not bad.any():return
    info=locate(bad,order,0)
    info.update(shape=list(x.shape),digest=bits(x),dtype=str(x.dtype),
                value=safe_number(x.flatten()[info["flat"]]),step=step)
    evidence.reject(where,**info,**context())


def compare(a,b,flip=False,where="replay-tensor",trail=None):
    if not a or len(a)!=len(b):evidence.reject(where,counts=[len(a),len(b)])
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        if flip:y=y.flip(0)
        if x.shape!=y.shape or x.dtype!=y.dtype or not torch.equal(bit_view(x),bit_view(y)):
            axis=1 if where=="independent-layout" and i==2 else 0
            row_count=x.shape[axis]
            detail=dict(layer_tensor=i,reverse=flip,trail=trail)
            if "cache" in where or where=="independent-prefix":
                detail.update(layer=i//2,component=("key","value")[i%2])
            if flip:detail["observed_order"]=list(reversed(range(row_count)))
            tensor_issue(where,x,y,order=list(range(row_count)),axis=axis,**detail)
    return len(a)


class Paired(Bank):
    def __init__(self,b,grid,smol,flip=False,audit=False,swap=False):
        assert not smol and b.M==384 and len(grid)==18
        self.order=list(range(18))[::(-1 if flip else 1)]
        assert not (flip and swap)
        if swap:self.order=self.order[9:]+self.order[:9]
        self.inv=[self.order.index(i) for i in range(18)]
        self.audit=audit
        self.step=-1
        self.decisions=[]
        self.trail=[]
        self.after=None
        self.calls=0
        physical=[grid[j] for j in self.order]
        device=b.ids.device
        ids=torch.tensor(physical,device=device)
        non=b.non[b.non<b.l]
        assert len(non)==18 and b.l==786
        assert non.tolist()==list(range(15))+[399,400,785]
        ids_expected=b.eng.tokenizer.convert_tokens_to_ids(["<|vision_end|>","<|vision_start|>","<|vision_end|>"])
        assert b.ids[0,non[-3:]].tolist()==ids_expected and b.ids[0,14].item()==ids_expected[1]
        keep=torch.cat((b.vi[ids],non.expand(18,-1)),1).sort(1).values
        assert (keep[:,1:]>keep[:,:-1]).all() and keep.max()<b.l
        self.origin=keep
        self.expected=b.pos[:,0,keep]
        super().__init__(b.eng,b,physical,smol)
        assert self.cut==len(non)+WIDTH
        self.require_tensor("prefix-positions",self.expected,self.p,axis=1)
        self.require_tensor("prefix-features",b.x[0,keep],self.x)
        self.require_tensor("visual-key-indices",b.ids[0,keep]!=b.eng.image_id,self.tags<0)
        assert len(cache_tensors(self.cache))==2*self.depth
        twins=[torch.tensor([self.inv[p[j]] for p in TWINS],device=device) for j in (0,1)]
        ok=[(bit_view(t).index_select(0,twins[0])==bit_view(t).index_select(0,twins[1])).all()
            for t in (self.x,self.tags,self.pre,*cache_tensors(self.cache))]
        ok.append((self.p[:,twins[0]]==self.p[:,twins[1]]).all())
        if not torch.stack(ok).all().item():
            for i,t in enumerate((self.x,self.tags,self.pre,*cache_tensors(self.cache),self.p.transpose(0,1))):
                if not ok[i].item():
                    left,right=(t.index_select(0,z) for z in twins)
                    u=int((bit_view(left)!=bit_view(right)).flatten(1).any(dim=1).int().argmax().item())
                    pair=TWINS[u]
                    more={}
                    if 3<=i<3+2*self.depth:more=dict(layer=(i-3)//2,component=("keys","values")[(i-3)%2])
                    tensor_issue("shared-prefix",left,right,canonical_rows=pair,
                                 physical_rows=[self.inv[v] for v in pair],tensor=i,
                                 context=self.trace_detail(),step=self.step,**more)
        self.details=dict(layers=self.depth,cut=self.cut,twins=len(TWINS),position=bits(self.p[:,self.inv]),
                          tags=bits(self.tags[self.inv]),prefix=bits(self.pre[self.inv]),suffix=bits(self.post[self.inv]),
                          cache_bytes=self.persist)

    def trace_detail(self):
        return dict(tokens=[t.flatten().tolist() for t in self.decisions],
                    trail=self.trail,order=self.order,completed_steps=len(self.decisions))

    def require_tensor(self,where,expected,actual,axis=0,**extra):
        if expected.dtype!=actual.dtype or not torch.equal(expected,actual):
            tensor_issue(where,expected,actual,order=self.order,axis=axis,step=self.step,
                         context=self.trace_detail(),**extra)

    def cache_guard(self,updated,ix,cut):
        checks=[]
        associations=[]
        for layer,(base,update) in enumerate(zip(self.cache.layers,updated.layers,strict=True)):
            for component in ("keys","values"):
                initial,last=getattr(base,component),getattr(update,component)
                if initial is None or last is None:
                    evidence.reject("missing-cache",layer=layer,component=component,step=self.step,
                                    context=self.trace_detail(),expected=None if initial is None else bits(initial),
                                    actual=None if last is None else bits(last))
                if (initial.shape[2]!=cut or initial.shape!=last[:,:,:cut].shape or initial.dtype!=last.dtype):
                    tensor_issue("cache-shape",initial.index_select(0,ix),last[:,:,:cut],order=self.order,
                                 layer=layer,component=component,step=self.step,context=self.trace_detail())
                checks.append((initial.index_select(0,ix)==last[:,:,:cut]).all())
                associations.append((layer,component,initial,last))
        if len(checks)!=2*self.depth:
            evidence.reject("cache-depth",expected=2*self.depth,actual=len(checks),context=self.trace_detail())
        if not torch.stack(checks).all().item():
            for ok,(layer,component,initial,last) in zip(checks,associations):
                if not ok.item():
                    tensor_issue("forked-prefix",initial.index_select(0,ix),last[:,:,:cut],
                                 order=self.order,layer=layer,component=component,step=self.step,
                                 context=self.trace_detail())
        return checks

    # The bank's decode path with explicit failure records at its first
    # comparisons. There is no change to token selection or the causal mask.
    def _decode(self,b,recipe,limit,smoke,reverse,access):
        assert 1<=limit<=32
        x,p,tags,cut=sources(b,self.choices)
        assert self.cut==cut and self.n==b.M
        self.require_tensor("retained-tags",self.tags,tags)
        self.require_tensor("retained-features",self.x,x[:,:cut])
        self.require_tensor("retained-positions",self.p,p[:,:,:cut],axis=1)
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
            expected=bias[:,None,:].expand(-1,seq-cut,-1).masked_fill((key>q)[None],-torch.inf)
            self.require_tensor("suffix-mask",expected,mask[:,0])
            self.require_tensor("suffix-start",prior[:,None],mask[:,:,0,:cut])
            self.require_tensor("suffix-end",bias,mask[:,0,-1])
            # Independently reconstruct the entire column bias vector from physical original indices.
            for j,((row,l,r),(v,w)) in enumerate(zip(recipe,counts,strict=True)):
                active=set(self.choices[row] if access is None else access[j])
                def elem(z):
                    if z<0:return 0.
                    if z not in active:return -math.inf
                    m,n=(l,v) if z<self.n else (r,w)
                    return math.log(m/n) if m else -math.inf
                target=torch.tensor([elem(t) for t in tags[row].tolist()],device=dev,dtype=prior.dtype)
                self.require_tensor("suffix-columns",target,prior[j],axis=None,physical_row=j,canonical_row=self.order[j])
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
            finite("first-logits",logits,self.order,0,self.trace_detail)
            scores=logits.topk(2,-1).values
            margin=(scores[:,0]-scores[:,1]).tolist()
            done=torch.zeros(width,device=dev,dtype=torch.bool);tokens=self.decisions
            for j in range(limit):
                assert out.past_key_values.get_seq_length()==seq+j
                y=out.logits[:,-1].argmax(-1,keepdim=True)
                tokens.append(y)
                for eos in self.eng.eos:done|=y[:,0]==eos
                if j+1==limit or done.all().item():break
                step=torch.nn.functional.pad(bias,(0,j+1))[:,None,None,:].contiguous()
                if smoke:
                    self.require_tensor("generated-mask",torch.nn.functional.pad(bias,(0,j+1)),step[:,0,0])
                out=self.call(step,pos[:,:,-1:]+j+1,input_ids=y,past_key_values=out.past_key_values)
                finite("generated-logits",out.logits[:,-1],self.order,j+1,self.trace_detail)
        finally:
            for h in hooks:h.remove()
            live=self.live;self.live=None
        assert self.cache.get_seq_length()==cut
        checks=self.cache_guard(out.past_key_values,ix,cut)
        hits=live['hits'] if smoke else 0
        if smoke:assert hits==self.depth*len(tokens)
        ans=self.eng.unpack(torch.cat(tokens,dim=1))
        assert max(a['generated'] for a in ans)==len(tokens)
        for a,m in zip(ans,margin,strict=True):a.update(margin=m)
        info=dict(layers=self.depth,verified=len(checks),cut=cut,seq=seq,hooks=hits,steps=len(tokens),
                  active=counts[::-1] if reverse else counts)
        return (ans[::-1],info,logits.flip(0)) if reverse else (ans,info,logits)

    def columns(self,pre):
        actions=recipe(self.order,pre)
        ix,base,counts=offsets(self.tags,self.n,actions,None)
        assert ix.tolist()==list(range(18))
        expected=[]
        for j,t,c in zip(self.order,self.tags.tolist(),counts,strict=True):
            k,h,s,two=ROWS[j]
            assert c==[k,WIDTH-k] and t.count(-1)==self.cut-WIDTH
            if k in (0,WIDTH):
                assert h==s==k and two==WIDTH-k and not base[len(expected)].count_nonzero()
            w,right=(h,WIDTH-h) if pre else (s,two)
            expected.append([0. if x<0 else (math.log(w/k) if w else -math.inf) if x<self.n else
                             (math.log(right/(WIDTH-k)) if right else -math.inf) for x in t])
        self.require_tensor("nominal-prefix" if pre else "nominal-suffix",
                            torch.tensor(expected,dtype=torch.float32,device=base.device),base)
        return base

    def record(self,mask,p):
        if self.audit:
            self.trail.append(dict(before=mask.shape[-1]-p.shape[-1],width=p.shape[-1],
                                   mask=bits(mask[self.inv]),position=bits(p[:,self.inv])))

    def call(self,mask,p,**payload):
        assert mask.dtype==torch.float32 and not reduced()
        if self.after is None:
            assert self.calls==0
            self.require_tensor("prefix-query-positions",self.expected,p,axis=1)
            self.pre,self.post=self.columns(True),self.columns(False)
            triangle=torch.ones((self.cut,self.cut),dtype=torch.bool,device=p.device).triu(1)
            neutral=torch.zeros((self.cut,self.cut),device=p.device,dtype=torch.float32).masked_fill_(triangle,-torch.inf)
            self.require_tensor("causal-prefix",neutral.expand(18,1,-1,-1),mask)
            actual=mask+self.pre[:,None,None,:]
            self.require_tensor("biased-prefix",self.pre[:,None,None,:].expand(-1,1,self.cut,-1).masked_fill(triangle,-torch.inf),actual)
            changed=(actual[:,0]!=0) & ~triangle[None]
            if (changed & (self.tags<0)[:,None,:]).any():
                self.require_tensor("nonvisual-columns",mask.masked_fill((self.tags>=0)[:,None,None,:],0),
                          actual.masked_fill((self.tags>=0)[:,None,None,:],0))
            per=(changed & (self.tags>=0)[:,:,None]).sum((1,2))
            other=(changed & (self.tags<0)[:,:,None]).sum((1,2))
            evidence.same("visual-visible-counts",[41616*(p!=k) for k,p,s,_ in ROWS],per[self.inv].tolist(),mask=bits(actual))
            evidence.same("other-visible-counts",[(2*k+288)*(p!=k) for k,p,s,_ in ROWS],other[self.inv].tolist(),mask=bits(actual))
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
        self.require_tensor("suffix-positions",expect.expand(-1,18,-1),p,axis=1)
        length=self.cut+self.after.shape[-1]+j
        self.require_tensor("suffix-key-mask",self.post[:,None,None,:].expand(-1,1,p.shape[-1],-1),
                            mask[:,:,:,:self.cut])
        self.require_tensor("neutral-end",torch.zeros((18,1,length-self.cut),dtype=mask.dtype,device=mask.device),
                            mask[:,:,-1,self.cut:])
        evidence.same("cache-length",length-p.shape[-1],payload["past_key_values"].get_seq_length(),step=j)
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
        self.decisions=[]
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
            if not torch.equal(bit_view(logits[u]),bit_view(logits[v])):
                tensor_issue("diagonal-logits",logits[u],logits[v],physical=[u,v],canonical=j,
                             batch=row,trail=self.trail,step=self.step)
            evidence.same("diagonal-answers",row["answers"][u],row["answers"][v],
                          physical=[u,v],canonical=j,batch=row,trail=self.trail,step=self.step)
        row["anchors"]=[bits(logits[self.inv[j]]) for j in DIAGONAL]
        return row,logits

