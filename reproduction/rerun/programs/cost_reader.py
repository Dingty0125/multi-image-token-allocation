"""Controlled split prefill, executable from compact KV pairs and a new prompt."""
import time,math,torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from coverage_reader import causal,fork_cache
from cord_pack import encode,user_template,bits
from one_gallery import One
from cost_design import planned_caches,schedule,need

def nbytes(v):return v.numel()*v.element_size()
def usage(cache):
    return sum(nbytes(v) for layer in cache.layers if layer.keys is not None for v in (layer.keys,layer.values))
def call(e,mask,pos,**kw):
    return e.net(**kw,position_ids=pos,attention_mask={'full_attention':mask},use_cache=True,
        return_dict=True,logits_to_keep=1)
def stamp(e):
    if e.device.type=='cuda':torch.cuda.synchronize(e.device)
    return time.perf_counter_ns()
class Clock:
    def __init__(self,e):
        self.e=e;self.bins={};self.dev=e.device
        if self.dev.type=='cuda':
            torch.cuda.reset_peak_memory_stats(self.dev)
            self.base=torch.cuda.memory_allocated(self.dev)
        else:self.base=0
        self.t=self.start=stamp(e)
    def mark(self,name):
        v=stamp(self.e);assert v>self.t and name not in self.bins
        self.bins[name]=v-self.t;self.t=v
    def report(self):
        peak=torch.cuda.max_memory_allocated(self.dev) if self.dev.type=='cuda' else 0
        end=torch.cuda.memory_allocated(self.dev) if self.dev.type=='cuda' else 0
        assert sum(self.bins.values())==self.t-self.start
        return dict(ns=self.bins,total=self.t-self.start,base=self.base,peak=peak,end=end)

def capture(e,b,ids,counts):
    x,pos=b.sparse([ids])
    dev=x.device;cut=b.l-b.N+len(ids)
    assert cut==14+2*len(counts)+len(ids)
    mask=causal(cut,0,dev,torch.zeros((1,cut),device=dev,dtype=torch.float32))
    with sdpa_kernel(SDPBackend.MATH):
        z=call(e,mask,pos[:,:,:cut].contiguous(),inputs_embeds=x[:,:cut].contiguous())
    assert z.past_key_values.get_seq_length()==cut
    return (z.past_key_values,counts,cut,14+2*len(counts)+len(counts)*max(b.h,b.w))

def suffix(e,prompt,pages,base):
    # Native text coordinates depend on all original grids, never on the retained count.
    text=user_template(e,prompt,pages)
    a,b=text.split(prompt)
    assert text.count(prompt)==1
    before=encode(e,a);tail=encode(e,prompt+b)
    assert before.count(e.image_id)==pages and e.image_id not in tail
    assert encode(e,text)==before+tail
    ids=torch.tensor([tail],device=e.device)
    x=e.net.get_input_embeddings()(ids)
    pos=(torch.arange(ids.shape[1],device=e.device)+base).expand(3,1,-1)
    return x,pos
def adjustment(counts,nominal,dev):
    assert len(counts)==len(nominal) and sum(nominal)==sum(counts)
    cut=sum(counts)+14+2*len(counts)
    out=torch.zeros((1,cut),device=dev,dtype=torch.float32)
    j=15
    for n,m in zip(counts,nominal,strict=True):
        if n!=m:
            assert min(n,m)>0
            out[:,j:j+n]=math.log(m/n)
        j+=n+2
    assert j==cut+1
    return out

def read_prefix(e,state,emb,positions,prior,timer):
    cache,counts,cut,base=state
    seq=cut+emb.shape[1]
    assert prior.shape==(1,cut)
    v=torch.nn.functional.pad(prior,(0,seq-cut))
    next_cache=fork_cache(cache,1)
    with sdpa_kernel(SDPBackend.MATH):
        z=call(e,causal(seq,cut,e.device,v),positions.contiguous(),inputs_embeds=emb.contiguous(),past_key_values=next_cache)
        logits=z.logits[:,-1]
        timer.mark('suffix')
        y=logits.argmax(-1,keepdim=True)
        codes=[y];last=positions[:,:,-1:]
        for j in (1,2,3):
            mask=torch.nn.functional.pad(v,(0,j))[:,None,None,:]
            z=call(e,mask,last+j,input_ids=y,past_key_values=z.past_key_values)
            y=z.logits[:,-1].argmax(-1,keepdim=True)
            codes.append(y)
        ids=torch.cat(codes,1)
        timer.mark('decode')
    assert z.past_key_values.get_seq_length()==seq+3 and cache.get_seq_length()==cut
    return ids,logits
def ordinary(e,b,ids,timer):
    packed=(b.x,b.pos) if ids is None else b.sparse([ids])
    timer.mark('pack')
    pf=e.prefill(packed)
    timer.mark('prefill')
    tokens=e.decode(pf,4,fixed=True)
    timer.mark('decode')
    return tokens,pf[0]
def summarize(timer,tokens,logits,primer,ids,mark,b=None):
    result=timer.report()
    assert tokens.shape==(1,4) and logits.argmax().item()==tokens[0,0].item()
    assert torch.isfinite(logits).all()
    result.update(output=tokens[0].tolist(),logits=bits(logits),route=primer,ids=ids,**mark)
    if b is not None:result['pack']=b.checks
    return result

class Saved:
    # No encoder, image, original full features or previous user tokens in a served state.
    def __init__(self,mode,d,views):
        self.mode=mode;self.d=d.copy();self.blocks=[];self.selections=[]
        self.views=views if need(mode,d) else None
    def bill(self):
        preview=self.views or []
        return dict(kv=sum(usage(block[0]) for block in self.blocks),states=len(self.blocks),
                    preview_values=sum(nbytes(k.values) for k in preview),preview_coords=sum(nbytes(k.coords) for k in preview))
def construct(e,feature,mode):
    timer=Clock(e)
    d=feature.d
    assert d['pages']==2
    y=Saved(mode,d,feature.compact(e) if need(mode,d) else None)
    b=One(e,feature.values,d['h'],d['w'],'Read the images.')
    timer.mark('setup')
    for j,pair in enumerate(planned_caches(mode)):
        ids,nums,_=schedule(mode,d,feature.rank,pair)
        y.blocks.append(capture(e,b,ids,nums))
        y.selections.append(ids)
        timer.mark('prefix'+str(j))
    return y,dict(cost=timer.report(),bytes=y.bill())
def serve(e,saved,request,selector,witness=None):
    timer=Clock(e)
    d=saved.d;mode=saved.mode
    route=selector(e,request,saved.views) if saved.views is not None else None
    winner=route['order'][0] if route else 0
    idx=winner if len(saved.blocks)>1 else 0
    state=saved.blocks[idx];counts=state[1]
    nominal=counts[:]
    if mode=='M':
        nominal[winner]=d['k']-d['k']//8;nominal[1-winner]=d['k']//8
    timer.mark('route')
    x,pos=suffix(e,request['prompt'],2,state[3])
    prior=adjustment(counts,nominal,e.device)
    timer.mark('pack')
    tokens,logits=read_prefix(e,state,x,pos,prior,timer)
    if witness is not None:
        assert torch.equal(witness.x[:,witness.l:],x) and torch.equal(witness.pos[:,:,witness.l:],pos)
        assert sum(counts)==d['k']
    return summarize(timer,tokens,logits,route,saved.selections[idx],
        dict(counts=counts,nominal=nominal,reader_text=x.shape[1],prefix=state[2]))
