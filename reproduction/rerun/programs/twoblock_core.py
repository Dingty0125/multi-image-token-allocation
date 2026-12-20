"""Two intact language blocks followed by physical hidden-state compaction on Qwen2.5-VL."""
import math,torch,time
from contextlib import nullcontext
from transformers import DynamicCache
from torch.nn.attention import sdpa_kernel,SDPBackend
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb as rope
from retained_bank import sources,fork,offsets
from coverage_reader import causal
from twoblock_design import STOP,LABELS,POL
from observed_pack import integer_rank

def timer(dev):
    if dev.type=='cuda':torch.cuda.synchronize(dev)
    return time.perf_counter()

def rank(b,d,x,rot):
    """Scores use the same full-sequence projection and rotary arrays consumed by each block."""
    a=d.self_attn;h=d.input_layernorm(x)
    proj=lambda op:op(h).reshape(1,h.shape[1],-1,a.head_dim).transpose(1,2)
    q,k=rope(proj(a.q_proj),proj(a.k_proj),*rot,a.rope_scaling['mrope_section'])
    keys=k.repeat_interleave(a.num_key_value_groups,dim=1).float().transpose(-1,-2)
    vis=k[:,:,b.vi].repeat_interleave(a.num_key_value_groups,dim=1).float().transpose(-1,-2)
    scores=(q[:,:,-1:].float()@keys)*a.scaling
    last=scores.softmax(-1).mean((0,1))[0,b.vi]
    conditional=[];unconditional=[];offset=b.l
    t=torch.arange(h.shape[1],device=h.device)
    for block in q[:,:,b.l:b.r].split(16,dim=2):
        end=offset+block.shape[2]
        conditional.append(((block.float()@vis)*a.scaling).softmax(-1).mean((0,1)))
        z=(block.float()@keys)*a.scaling
        prob=z.masked_fill(t[None,:]>t[offset:end,None],-torch.inf).softmax(-1)
        unconditional.append(prob.mean((0,1))[:,b.vi])
        offset=end
    assert offset==b.r
    word=torch.cat(conditional)
    value=(word.double()*2**36).round().long().sum(0)
    full=torch.cat(unconditional)
    assert word.shape==full.shape==(len(b.user),b.N)
    assert last.shape==(b.N,) and torch.isfinite(last).all()
    assert 0.<float(last.sum())<=1.00001
    assert torch.isfinite(full).all() and full.sum(1).max()<=1.00001
    assert abs(float(value.sum())/2**36-len(b.user))<1e-3
    out=(last.tolist(),full.double().mean(0).tolist(),value.tolist())
    return out,k

def memory(cache):
    return sum(x.numel()*x.element_size() for l in cache.layers if l.keys is not None for x in (l.keys,l.values))

def compare_logits(u,v):
    assert u.shape==v.shape
    u=u.float();v=v.float()
    out=dict(cos=torch.nn.functional.cosine_similarity(u,v).tolist(),
        top=(u.argmax(-1)==v.argmax(-1)).tolist(),max_abs=(u-v).abs().amax(-1).tolist())
    assert min(out['cos'])>.99
    return out

def equal_history(base,new,ix,layers):
    check=[]
    for i in layers:
        old,now=base.layers[i],new.layers[i]
        for x,y in ((old.keys,now.keys),(old.values,now.values)):
            assert x.shape[2]<=y.shape[2]
            check.append((x.index_select(0,ix)==y[:,:,:x.shape[2]]).all())
    assert check and torch.stack(check).all().item()
    return len(check)

class Blocks:
    def __init__(self,b,smoke):
        self.b=b;self.e=e=b.eng;self.dev=b.device
        self.lm=lm=e.net.model.language_model
        self.depth=len(lm.layers);self.limit=b.x.shape[1]
        assert self.depth>STOP and not lm.has_sliding_layers and lm.config._attn_implementation=='sdpa'
        assert all(d.attention_type=='full_attention' for d in lm.layers)
        self.low=range(STOP);self.high=range(STOP,self.depth)
        self.front=self.new()
        self.scores={};self.keys=0
        t=timer(self.dev)
        self.h=self.forward(b.x,b.pos,self.front,self.low,None,probe=True)
        self.front_seconds=timer(self.dev)-t
        assert self.keys==STOP and tuple(self.scores)==LABELS
        assert self.limit==self.h.shape[1] and self.front.get_seq_length()==self.limit
        assert all(self.front.layers[i].keys is None for i in self.high)
        if smoke:assert self.scores['L0.conditional']==integer_rank(b)

    def new(self):
        return DynamicCache(config=self.lm.config)
    def forward(self,x,p,cache,span,mask,probe=False,watch=None):
        past=cache.get_seq_length(span.start)
        assert p.shape==(3,x.shape[0],x.shape[1])
        stop=past+x.shape[1]
        if mask is not None:assert mask.shape==(len(x),1,x.shape[1],stop)
        else:assert past==0 or x.shape[1]==1
        pos=torch.arange(past,stop,device=x.device)
        rot=self.lm.rotary_emb(x,p)
        if watch is not None:watch['mask']=mask
        for i in span:
            d=self.lm.layers[i]
            assert i==d.self_attn.layer_idx and cache.get_seq_length(i)==past
            if probe:
                assert span==self.low and past==0 and len(x)==1
                result,expected=rank(self.b,d,x,rot)
                for key,score in zip(LABELS[3*i:3*i+3],result,strict=True):self.scores[key]=score
            x=d(x,attention_mask=mask,position_ids=None,past_key_values=cache,
                output_attentions=False,use_cache=True,cache_position=pos,position_embeddings=rot)[0]
            assert cache.get_seq_length(i)==stop
            if probe:
                assert torch.equal(cache.layers[i].keys,expected)
                self.keys+=1
        return x

    def compact(self,choices):
        b=self.b;dev=self.dev
        _,p,tags,cut=sources(b,choices)
        sel=torch.tensor(choices,device=dev)
        keep=torch.cat((b.vi[sel],b.non.expand(len(sel),-1)),dim=1).sort(1).values
        assert torch.equal(p,b.pos[:,0,keep]) and cut==18+len(choices[0])
        x=self.h[0,keep]
        assert torch.equal(x[:,cut:],self.h[:,b.l:].expand(len(choices),-1,-1))
        return x,p,tags,cut

    def project(self,x):
        return self.e.net.lm_head(self.lm.norm(x[:,-1:]))[:,-1].float()
    def check(self,lo,hi,seq,t):
        assert all(lo.get_seq_length(i)==self.limit+t for i in self.low)
        assert all(hi.get_seq_length(i)==seq+t for i in self.high)
        assert all(lo.layers[i].keys is None for i in self.high)
        assert all(hi.layers[i].keys is None for i in self.low)

    def generate(self,x,pos,upper,cap,bias=None,watch=None):
        width=len(x);device=x.device
        ix=torch.zeros(width,device=device,dtype=torch.long)
        lower=fork(self.front,ix)
        seq=upper.get_seq_length(STOP)
        if bias is not None:assert bias.shape==(width,seq)
        assert torch.equal(pos,self.b.pos[:,:,-1:].expand(-1,width,-1))
        logits=self.project(x);assert torch.isfinite(logits).all()
        top=logits.topk(2,dim=1).values
        keep=(top[:,0]-top[:,1]).tolist()
        done=torch.zeros(width,dtype=torch.bool,device=device)
        value=logits;output=[]
        for j in range(cap):
            self.check(lower,upper,seq,j)
            tok=value.argmax(-1,keepdim=True);output.append(tok)
            for eos in self.e.eos:done|=tok[:,0]==eos
            if j+1==cap or done.all().item():break
            nextpos=pos+j+1
            h=self.e.net.get_input_embeddings()(tok)
            h=self.forward(h,nextpos,lower,self.low,None)
            if bias is None:mask=None
            else:mask=torch.nn.functional.pad(bias,(0,j+1))[:,None,None,:].contiguous()
            with (nullcontext() if bias is None else sdpa_kernel(SDPBackend.MATH)):
                v=self.forward(h,nextpos,upper,self.high,mask,watch=watch)
            value=self.project(v)
        tokens=torch.cat(output,dim=1)
        preds=self.e.unpack(tokens)
        assert max(a['generated'] for a in preds)==tokens.shape[1]
        for pred,m in zip(preds,keep,strict=True):pred['margin']=m
        n=equal_history(self.front,lower,ix,self.low)
        assert n==2*STOP
        return preds,logits,tokens

    def ordinary(self,choices,cap):
        x,p,tags,cut=self.compact(choices)
        upper=self.new()
        h=self.forward(x,p,upper,self.high,None)
        info=dict(low=self.limit,high=x.shape[1],width=len(x),
                  kv=memory(self.front)+memory(upper)//len(x))
        y,z,t=self.generate(h,p[:,:,-1:],upper,cap)
        return y,z,t,info

    def verify_stock(self,choice,cap):
        """Independent stock forward. Remove disallowed states in a prehook at layer two."""
        e=self.e;b=self.b
        ids=set(choice)
        visible=b.vi.tolist();discard={j for i,j in enumerate(visible) if i not in ids}
        keep=torch.tensor([j for j in range(self.limit) if j not in discard],device=self.dev)
        assert len(keep)==self.limit-len(visible)+len(ids) and len(choice)==len(ids)
        def crop(d,args,kw):
            assert kw['attention_mask'] is None and kw['position_ids'] is None
            idx=d.self_attn.layer_idx
            if idx==STOP:
                assert torch.equal(args[0],self.h)
                args=(args[0].index_select(1,keep),*args[1:])
            assert args[0].shape[1]==len(keep)
            kw['position_embeddings']=tuple(u.index_select(2,keep) for u in kw['position_embeddings'])
            kw['cache_position']=torch.arange(len(keep),device=self.dev)
            return args,kw
        handles=[]
        if discard:
            handles=[self.lm.layers[i].register_forward_pre_hook(crop,with_kwargs=True) for i in self.high]
        try:ref=e.prefill((b.x,b.pos))
        finally:
            for handle in handles:handle.remove()
        assert [ref[1].get_seq_length(i) for i in range(self.depth)]==[self.limit]*STOP+[len(keep)]*len(self.high)
        z0=ref[0].float()
        tok=e.decode(ref,cap,fixed=True)
        assert [ref[1].get_seq_length(i) for i in range(self.depth)]==[self.limit+cap-1]*STOP+[len(keep)+cap-1]*len(self.high)
        out,z,other,info=self.ordinary([choice],cap)
        stat=compare_logits(z0,z)
        stat['same_tokens']=torch.equal(tok[:,:other.shape[1]],other)
        stat['steps']=other.shape[1]
        stat['actual']=info
        assert stat['same_tokens'] and all(stat['top'])
        # Force a cached step even if the stock first output is already EOS.
        cache=self.new();x,p,_,_=self.compact([choice])
        self.forward(x,p,cache,self.high,None)
        early=fork(self.front,torch.zeros(1,dtype=torch.long,device=self.dev))
        u=tok[:,:1];p1=b.pos[:,:,-1:]+1
        h=self.forward(e.net.get_input_embeddings()(u),p1,early,self.low,None)
        nxt=self.project(self.forward(h,p1,cache,self.high,None))
        stat['step']=bool(torch.equal(nxt.argmax(-1),tok[:,1]))
        assert stat['step']
        self.check(early,cache,len(keep),1)
        return stat

class Upper:
    def __init__(self,core,plan):
        self.core=core;self.plan=plan
        x,p,tags,cut=core.compact(plan['masks'])
        self.tags=tags;self.cut=cut;self.seq=x.shape[1]
        self.cache=core.new()
        bias=torch.zeros((len(x),cut),device=x.device,dtype=torch.float32)
        with sdpa_kernel(SDPBackend.MATH):
            core.forward(x[:,:cut].contiguous(),p[:,:,:cut].contiguous(),self.cache,
                         core.high,causal(cut,0,x.device,bias))
        self.x=x[:1,cut:];self.p=p[:,:1,cut:]
        self.persist=memory(self.cache)
        assert self.persist>0
    def run(self,rules,cap,smoke):
        c=self.core;u=len(rules);seq=self.seq
        ix,base,counts=offsets(self.tags,c.b.M,rules,None)
        active=torch.nn.functional.pad(base,(0,seq-self.cut))
        mask=causal(seq,self.cut,c.dev,active)
        upper=fork(self.cache,ix)
        watch=None;handles=[]
        if smoke:
            watch=dict(hits=0)
            def check(m,a,k):
                assert k['attention_mask'] is watch['mask']
                watch['hits']+=1
            handles=[c.lm.layers[i].self_attn.register_forward_pre_hook(check,with_kwargs=True) for i in c.high]
            assert torch.equal(mask[:,0,-1],active)
            assert torch.equal(mask[:,0,0,:self.cut],base)
            assert torch.equal(mask[:,0,:,self.cut:].isneginf(),
                    torch.ones((seq-self.cut,seq-self.cut),device=c.dev,dtype=torch.bool).triu(1).expand(u,-1,-1))
            for j,((k,s,t),(v,w)) in enumerate(zip(rules,counts,strict=True)):
                expected=[0. if site<0 else math.log(s/v if site<c.b.M else t/w) for site in self.tags[k].tolist()]
                assert torch.equal(torch.tensor(expected,device=c.dev,dtype=base.dtype),base[j])
        try:
            pos=self.p.expand(-1,u,-1).contiguous()
            with sdpa_kernel(SDPBackend.MATH):
                y=c.forward(self.x.expand(u,-1,-1).contiguous(),pos,upper,c.high,mask,watch=watch)
            pred,logits,tokens=c.generate(y,pos[:,:,-1:],upper,cap,active,watch)
        finally:
            for h in handles:h.remove()
        count=equal_history(self.cache,upper,ix,c.high)
        assert count==2*len(c.high) and self.cache.get_seq_length(STOP)==self.cut
        hooks=watch['hits'] if watch else 0
        if smoke:assert hooks==tokens.shape[1]*len(c.high)
        return pred,logits,dict(layers=c.depth,low=c.limit,high=seq,steps=tokens.shape[1],active=counts,
                    hooks=hooks,early_verified=2*STOP,late_verified=count,cut=self.cut,prefix_kv=self.persist)

    def verified(self,cap,smoke,fail):
        rules=self.plan['rules']
        y,z,checks=self.run(rules,cap,smoke)
        if smoke:
            rev,r,t=self.run(rules[::-1],cap,True)
            t['active']=t['active'][::-1]
            if y!=rev[::-1] or not torch.equal(z,r.flip(0)) or t!=checks:
                fail(dict(check='permutation',pred=y,rev=rev[::-1],checks=checks,opposite=t,
                          max_abs=float((z-r.flip(0)).abs().max())))
                raise ValueError('controlled row permutation')
        return dict(zip(POL,y,strict=True)),z,checks
