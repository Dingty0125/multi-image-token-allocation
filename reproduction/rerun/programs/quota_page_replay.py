"""Development-only reconstruction by original image positions and absolute key indices."""
import math
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from cord_pack import bits
from operand_diagnostic import compare as drift
from quota_page_grid import compare,cache_tensors,layers,Paired
from quota_page_design import GRID,LIMIT


def ordering(weights):
    if weights is not None:
        assert len(weights)==2
        return [[u*768+i for i in sorted(range(768),key=lambda k:(-z[k],k))]
                for u,z in enumerate(weights)]
    remaining=list(range(81));chosen=[]
    for j in range(81):
        def key(k):
            x,y=divmod(k,9)
            if not chosen:return (x-4)**2+(y-4)**2,k
            return -min((x-r//9)**2+(y-r%9)**2 for r in chosen),k
        sel=min(remaining,key=key)
        remaining.remove(sel);chosen.append(sel)
    return [[p*405+i+81*t for i in chosen for t in range(5)] for p in (0,1)]


def reconstruct(b,weights):
    ids=b.ids[0].tolist()
    left,right=ordering(weights)
    raw=[j for j,k in enumerate(ids) if k==b.eng.image_id]
    first=raw[:len(left)]
    second=raw[len(left):]
    assert len(first)==len(second)==b.M and max(second)<b.l
    text=[j for j in range(len(ids)) if ids[j]!=b.eng.image_id]
    order=[];prefix=[];suffix=[]
    cut=b.l-2*len(first)+384
    # Read off the original site quotas and two sums separately from the design.
    counts=(48,48,48,48,48,336,336,336,336,48,0,48,48,336,336,336,384,336)
    early=counts
    if GRID=="a":late=(48,288,192,0,96,384,96,192,336,48,0,24,12,288,360,372,384,336)
    elif GRID=="b":late=(48,288,384,0,372,384,96,0,336,48,0,360,336,12,24,48,384,336)
    else:raise ValueError("invalid grid")
    first_keys=set(first)
    second_keys=set(second)
    for n,h,s in zip(counts,early,late,strict=True):
        selected=set(raw[t] for t in left[:n]+right[:384-n])
        assert len(selected)==384
        labels=sorted(text+list(selected))
        assert labels[cut:]==list(range(b.l,len(ids)))
        order.append(labels)
        for value,out in ((h,prefix),(s,suffix)):
            def shift(i):
                if i in first_keys:
                    assert n>0
                    return -math.inf if value==0 else math.log(value/n)
                if i in second_keys:
                    assert n<384
                    return -math.inf if value==384 else math.log((384-value)/(384-n))
                return 0.
            vec=[shift(i) for i in labels[:cut]]
            if n in (0,384):assert n==value and not any(vec)
            assert vec.count(-math.inf)==(n if value==0 else 384-n if value==384 else 0)
            out.append(vec)
    dev=b.ids.device
    idx=torch.tensor(order,device=dev)
    x=b.x[0,idx]
    p=b.pos[:,0,idx]
    before=torch.tensor(prefix,dtype=torch.float32,device=dev)
    after=torch.tensor(suffix,dtype=torch.float32,device=dev)
    def mask(previous,queries):
        length=previous+queries
        q=torch.arange(previous,length,device=dev)
        k=torch.arange(length,device=dev)
        z=torch.zeros((18,1,queries,length),device=dev,dtype=torch.float32)
        z[:,:,:,:cut]=torch.where((q<cut)[None,None,:,None],before[:,None,None,:],
                                    after[:,None,None,:])
        return z.masked_fill(k[None,:]>q[:,None],-torch.inf).contiguous()
    return x,p,idx,mask,cut


def replay(b,bank,weights,row,logits,limit):
    e=b.eng
    x,p,idx,mask,cut=reconstruct(b,weights)
    assert torch.equal(idx[:,:cut],bank.origin) and cut==bank.cut
    compare([bank.x,bank.p],[x[:,:cut],p[:,:,:cut]])
    records=[]
    def call(pos,emb=None,saved=None,ids=None):
        prior=saved.get_seq_length() if saved is not None else 0
        width=pos.shape[-1]
        actual=mask(prior,width)
        args=dict(position_ids=pos[0] if bank.smol else pos,logits_to_keep=1,
                  attention_mask=actual if bank.smol else {"full_attention":actual},
                  return_dict=True,use_cache=True)
        if saved is not None:args["past_key_values"]=saved
        if ids is not None:args["input_ids"]=ids
        else:args["inputs_embeds"]=emb
        seen=set()
        def check(mod,_,kwargs):
            assert kwargs["attention_mask"] is actual and id(mod) not in seen
            seen.add(id(mod))
        handles=[l.self_attn.register_forward_pre_hook(check,with_kwargs=True) for l in layers(e,bank.smol)]
        try:out=e.net(**args)
        finally:
            for h in handles:h.remove()
        assert len(seen)==bank.depth and out.past_key_values.get_seq_length()==prior+width
        records.append(dict(before=prior,width=width,mask=bits(actual),position=bits(pos)))
        return out
    with sdpa_kernel(SDPBackend.MATH):
        whole=call(p.contiguous(),x.contiguous())
        direct=whole.logits[:,-1].float().clone()
        assert torch.isfinite(direct).all()
        del whole
        prefix=call(p[:,:,:cut].contiguous(),x[:,:cut].contiguous())
        n=compare(cache_tensors(prefix.past_key_values),cache_tensors(bank.cache))
        state=call(p[:,:,cut:].contiguous(),x[:,cut:].contiguous(),prefix.past_key_values)
        split=state.logits[:,-1].float()
        compare([split],[logits])
        changes=drift(direct,split)
        assert len(changes)==18 and min(r["cos"] for r in changes)>.99,changes
        paths=[[] for j in range(18)]
        gaps=[[] for j in range(18)]
        for step in range(limit):
            score=state.logits[:,-1].float()
            assert torch.isfinite(score).all()
            tok=score.argmax(1,keepdim=True)
            t=score.topk(2,dim=1).values
            for j,(val,gap) in enumerate(zip(tok[:,0].tolist(),(t[:,0]-t[:,1]).tolist(),strict=True)):
                if not paths[j] or paths[j][-1] not in e.eos:
                    paths[j].append(val);gaps[j].append(gap)
            if step+1==limit or all(t[-1] in e.eos for t in paths):break
            state=call(p[:,:,-1:]+step+1,saved=state.past_key_values,ids=tok)
        assert paths==[r["tokens"] for r in row["answers"]]
        assert gaps==[r["gaps"] for r in row["answers"]]
        assert len(records)==row["check"]["steps"]+2 and n==2*bank.depth
        assert bank.trail==records[1:]
        return dict(calls=records,matched=bank.trail.copy(),checked=n,tokens=paths,gaps=gaps,drift=changes,
                    direct=bits(direct),split=bits(split))


def verify(b,bank,layout,weights,row,logits,limit=LIMIT):
    evidence=replay(b,bank,weights,row,logits,limit)
    for flip in (False,True):
        repl=Paired(b,layout,bank.smol,flip,audit=True)
        other,scores=repl.read(b,limit)
        if flip:
            other["answers"].reverse()
            other["check"]["active"].reverse()
        assert repl.trail==evidence["matched"]
        assert row==other,("layout",flip)
        compare([logits],[scores],flip)
        assert compare(cache_tensors(bank.cache),cache_tensors(repl.cache),flip)==2*bank.depth
        evidence["reversed" if flip else "fresh"]=dict(rows=18,checked=2*bank.depth,first=bits(scores),matched=repl.trail.copy())
        del repl
    return evidence
